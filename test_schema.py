"""Checks that schema.sql has every column the ingest code reads and writes.

Run:  python -m unittest test_schema -v   (no database or network needed)
"""
import re
import unittest
from pathlib import Path

HERE = Path(__file__).parent
SQL = (HERE / "schema.sql").read_text(encoding="utf-8")
CODE = (HERE / "ingest_rag_pgvector_v3.py").read_text(encoding="utf-8")


def schema_columns(table):
    body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", SQL, re.S).group(1)
    pairs = re.findall(r"^\s{4}(\w+)\s+([A-Za-z]+(?:\[\])?)", body, re.M)
    return {name: kind for name, kind in pairs if name != "UNIQUE"}


class SchemaMatchesIngest(unittest.TestCase):
    def test_every_inserted_column_exists(self):
        for table in ("source_files", "chunks", "pdf_doc_summaries"):
            found = re.search(rf"INSERT INTO {table}\s+\((.*?)\)", CODE, re.S)
            for column in re.findall(r"\w+", found.group(1)):
                self.assertIn(column, schema_columns(table), f"{table}.{column}")

    def test_every_tracked_file_column_exists(self):
        found = re.search(r'"SELECT (file_path, id, [^"]*?)\s*"\s*"FROM source_files"', CODE)
        for column in re.findall(r"\w+", found.group(1)):
            self.assertIn(column, schema_columns("source_files"), f"source_files.{column}")

    def test_tags_are_a_list(self):
        self.assertEqual(schema_columns("source_files")["tags"], "TEXT[]")


if __name__ == "__main__":
    unittest.main()
