"""Command line entry point for offline application and adapter authors."""

import argparse
import json
import sys
from pathlib import Path
from importlib.resources import files

from .authoring import author_artifact
from ..plugins.package import inspect_package
from ..ui_model.catalog import CompositionCatalog, _CATALOG_BYTES
from ..ui_model.composition import CompositionError, _MAX_BYTES


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate SDK manifest field.")
    return fields


def _validate_ui(args):
    with args.catalog.open("rb") as stream:
        try:
            catalog = CompositionCatalog.decode(stream.read(_CATALOG_BYTES + 1))
        except (ValueError, TypeError):
            raise CompositionError("invalid_catalog") from None
    with args.document.open("rb") as stream:
        plan = catalog.validate(stream.read(_MAX_BYTES + 1))
    sys.stdout.buffer.write(plan.encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest", help="Export the local SDK contract as JSON")
    check = commands.add_parser("check", help="Check a saved SDK contract against this installation")
    check.add_argument("required", type=Path)
    clients = {}
    for path in files(__package__).iterdir():
        if path.name.endswith("_example.py") and path.is_file():
            command = path.name[:-3].replace("_", "-")
            name = "application" if command == "application-example" else command
            clients[name] = path
            commands.add_parser(name, help="Write an offline SDK client").add_argument("output", type=Path)
    ui = commands.add_parser("validate-ui", help="Check a composition against an exported host catalog")
    ui.add_argument("catalog", type=Path)
    ui.add_argument("document", type=Path)
    for name in ("template", "build"):
        command = commands.add_parser(name)
        command.add_argument("catalog", type=Path)
        command.add_argument("operation")
        command.add_argument("revision", type=int)
        command.add_argument("provider")
        command.add_argument("version")
        if name == "build":
            command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("manifest", "check"):
        from ..sdk import compare_sdk, sdk_manifest
        if args.command == "manifest":
            result = sdk_manifest()
        else:
            try:
                with args.required.open("rb") as stream:
                    data = stream.read(1024 * 1024 + 1)
                if len(data) > 1024 * 1024:
                    raise ValueError("SDK manifest too large.")
                result = compare_sdk(json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields))
            except (OSError, ValueError, RecursionError):
                parser.exit(2, '{"code": "invalid_manifest"}\n')
        print(json.dumps(result, sort_keys=True))
        if not result.get("compatible", True):
            parser.exit(1)
        return
    try:
        if args.command == "validate-ui":
            return _validate_ui(args)
        if args.command in clients:
            data = clients[args.command].read_bytes()
            with args.output.open("xb") as stream:
                stream.write(data)
            return
        catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
        source = args.source.read_text(encoding="utf-8") if args.command == "build" else None
        result = author_artifact(catalog, args.operation, args.revision, args.provider,
                                 args.version, source)
        data = result.encode("utf-8") if isinstance(result, str) else result
        with args.output.open("xb") as stream:
            stream.write(data)
        if args.command == "build":
            print(inspect_package(data)[1].digest.sha256)
    except CompositionError as error:
        diagnostic = {"code": error.code, "path": error.path, "instance_id": error.instance_id}
        parser.exit(1, json.dumps(diagnostic) + "\n")
    except (OSError, KeyError, ValueError, TypeError, SyntaxError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
