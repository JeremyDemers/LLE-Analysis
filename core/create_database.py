"""Create the local LLE SQLite database."""

from core.database_crud import initialize_database


def main() -> None:
    path = initialize_database()
    print(f"Database ready: {path}")


if __name__ == "__main__":
    main()
