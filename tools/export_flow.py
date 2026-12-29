"""Export daily net large-order turnover shares from MySQL for flow_check.py."""

import argparse
import csv
import getpass
import os
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import mysql.connector


# Money flow is in 10,000 CNY and daily turnover is in 1,000 CNY.
FLOW_SQL = """
SELECT m.ts_code AS Instrument,
       DATE_FORMAT(m.trade_date, '%Y-%m-%d') AS `Date`,
       10.0 * ((m.buy_lg_amount + m.buy_elg_amount) -
               (m.sell_lg_amount + m.sell_elg_amount)) / NULLIF(d.amount, 0) AS F
FROM ts_quotation_moneyflow AS m
JOIN ts_quotation_daily AS d
  ON m.ts_code = d.ts_code AND m.trade_date = d.trade_date
WHERE m.trade_date BETWEEN %s AND %s
"""


def trade_date(value: str) -> str:
    fmt = "%Y-%m-%d" if "-" in value else "%Y%m%d"
    return datetime.strptime(value, fmt).strftime("%Y%m%d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Set AIQ_MYSQL_PASSWORD or enter the password when prompted.",
    )
    parser.add_argument("--host", default=os.getenv("AIQ_MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.getenv("AIQ_MYSQL_PORT", "3306"))
    parser.add_argument(
        "--user", default=os.getenv("AIQ_MYSQL_USER") or getpass.getuser()
    )
    parser.add_argument(
        "--database", default=os.getenv("AIQ_MYSQL_DATABASE", "stock_info")
    )
    parser.add_argument(
        "--start", type=trade_date, default="20211201", help="First date, YYYYMMDD"
    )
    parser.add_argument(
        "--end", type=trade_date, default="20250531", help="Last date, YYYYMMDD"
    )
    parser.add_argument("--out", type=Path, default=Path("flow.csv"), help="Output CSV")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must not be later than --end")
    if args.out.suffix.lower() != ".csv":
        parser.error("--out must be a CSV file")
    return args


def export_flow(connection, start: str, end: str, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with closing(connection.cursor(buffered=False)) as cursor:
        cursor.execute(FLOW_SQL, (start, end))
        # Publish the CSV only after the entire result has been written.
        with TemporaryDirectory(dir=out.parent) as directory:
            temp = Path(directory) / out.name
            with temp.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Instrument", "Date", "F"])
                while rows := cursor.fetchmany(10000):
                    writer.writerows(rows)
                    count += len(rows)
            if not count:
                raise ValueError(f"No matching records for {start} to {end}")
            temp.replace(out)
    return count


def main():
    args = parse_args()
    password = os.getenv("AIQ_MYSQL_PASSWORD")
    if password is None:
        password = getpass.getpass(f"MySQL password for {args.user}@{args.host}: ")
    config = dict(
        host=args.host,
        port=args.port,
        user=args.user,
        password=password,
        database=args.database,
        charset="utf8mb4",
        connection_timeout=15,
    )
    ca = os.getenv("AIQ_MYSQL_SSL_CA")
    if ca:
        config.update(ssl_ca=ca, ssl_verify_cert=True, ssl_verify_identity=True)
    with closing(mysql.connector.connect(**config)) as connection:
        count = export_flow(connection, args.start, args.end, args.out)
    print(f"Exported {count:,} rows to {args.out}")


if __name__ == "__main__":
    main()
