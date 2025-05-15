import glob
import sqlite3


def collect_files():
    file_pattern = "**/jax_forge/data_storage/stores_to_combine/*.db"
    files = glob.glob(file_pattern, recursive=True)
    return files


def get_strikes(conn: sqlite3.Connection, series_id: str):
    query = f"SELECT * from strike where series_id = '{series_id}'"
    cur = conn.cursor()
    cur.execute(query)
    return cur.fetchall()


def add_series(conn: sqlite3.Connection, series: tuple):
    cur = conn.cursor()
    cur.execute("INSERT INTO part_series VALUES (?,?,?,?,?,?)", series)


def add_strikes(conn: sqlite3.Connection, strike_list: list[tuple]):
    cur = conn.cursor()
    cur.executemany("INSERT INTO strike VALUES (?,?,?,?,?)", strike_list)



def get_strikes_by_series(conn: sqlite3.Connection):
    query = "SELECT * from part_series"
    cur = conn.cursor()
    cur.execute(query)
    return cur.fetchall()


def check_series_unique(conn: sqlite3.Connection, series_id: str):
    query = f"SELECT id from part_series WHERE id = '{series_id}'"
    cur = conn.cursor()
    cur.execute(query)
    res = cur.fetchone()
    return res is None


def combine(main_db: sqlite3.Connection, db_to_combine: str):
    print(f"Connecting to {db_to_combine}")
    secondary_db = sqlite3.connect(db_to_combine)

    # only need to combine strikes and series
    # press info and target parts should be unchanged between all versions
    series_list = get_strikes_by_series(secondary_db)

    for series in series_list:
        if check_series_unique(main_db, series[-1]):
            add_series(main_db, series)

            strikes = get_strikes(secondary_db, series[-1])
            add_strikes(main_db, strikes)
        else:
            print(series[-1], "found in main DB, skipping...")


def main(main_db_name="database"):
    file_pattern = f"**/jax_forge/data_storage/{main_db_name}.db"
    files = glob.glob(file_pattern, recursive=True)
    main = sqlite3.connect(files[0], check_same_thread=False)
    print("Connected to", files[0])

    dbs = collect_files()

    for db in dbs:
        combine(main, db)

    main.commit()


if __name__ == "__main__":
    main()
