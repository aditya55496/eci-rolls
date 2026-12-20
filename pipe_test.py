#!/usr/bin/env python3
"""Ingest one local PDF to the bucket and seed one OCR item — to prove the
hub-driven OCR loop end to end. Usage: pipe_test.py <pdf> <ac> <part>"""
import sys
from scrape_hub_client import register_project, seed_queue, HubClient

PROJECT = "s28-ocr"
pdf_path, ac, part = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

print("register:", register_project(PROJECT, title="S28 OCR"))

hub = HubClient(PROJECT)
data = open(pdf_path, "rb").read()
res = hub.upload_many([(f"pdf/{ac}/{part}.pdf", data, "application/pdf")])
pdf_key = res[0]["key"]
print("uploaded PDF ->", pdf_key, f"({res[0]['bytes']} bytes)")
hub.close()

r = seed_queue(PROJECT, [{"key": f"{ac}-{part}",
                          "payload": {"ac": ac, "part": part, "pdf_key": pdf_key},
                          "partition_id": part}])
print("seeded OCR item:", r)
