import argparse

from commands import ingest, search


def main():
    parser = argparse.ArgumentParser(description="Kpriss2Dev - Hybrid Medical Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest medical data into Qdrant")
    ingest_parser.add_argument("--csv", required=True, help="Path to CSV file")

    # search command
    search_parser = subparsers.add_parser("search", help="Search medical records")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--limit", type=int, default=10, help="Number of results")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest.run(args.csv)
    elif args.command == "search":
        search.run(args.query, args.limit)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
