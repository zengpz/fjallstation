"""The command `fjallstation`.

    fjallstation image                        build the task image (needs Docker)
    fjallstation example <folder>             write a small example of the data, to try the tool kit
    fjallstation server --fardkost <folder>   start the server that sends the data and gives tasks and rewards
    fjallstation check --fardkost <folder>    read and check every task of a data folder
"""

import argparse
import sys


def main(argv: list | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["server"]:                                    # the server reads its own options
        from fjallstation import server
        return server.main(argv[1:])
    parser = argparse.ArgumentParser(prog="fjallstation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("image", help="build the task image")
    example = commands.add_parser("example", help="write a small example of the data")
    example.add_argument("folder", help="the folder for the data, for example ./fardkost")
    commands.add_parser("server", help="start the server; see: fjallstation server --help")
    check = commands.add_parser("check", help="read and check every task of a data folder")
    check.add_argument("--fardkost", default="fardkost", help="the folder with the data (default: ./fardkost)")
    args = parser.parse_args(argv)
    if args.command == "check":
        from fjallstation import server
        numbers, faults = server.check(args.fardkost)
        print(f"fjallstation check: {numbers}")
        for fault in faults:
            print(f"  fault: {fault}")
        print(f"  {len(faults)} faults" if faults else "  all tasks are in order")
        sys.exit(1 if faults else 0)
    from fjallstation import image
    if args.command == "image":
        image.build()
    elif args.command == "example":
        from fjallstation import example as maker
        print(f"Example data written: {maker.make(args.folder)}")


if __name__ == "__main__":
    main()
