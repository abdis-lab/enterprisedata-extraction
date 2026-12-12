"""Regenerate the sample documents in ./samples (requires the dev group: reportlab).

    uv run --group dev python scripts/make_samples.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _pdf(path: Path, blocks: list[tuple[str, int, list[str]]], footer: str) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.setTitle(path.stem)
    y = 750
    for font, size, lines in blocks:
        c.setFont(font, size)
        for line in lines:
            c.drawString(48, y, line)
            y -= size + 5
        y -= 8
    c.setFont("Helvetica-Oblique", 7)
    c.drawString(48, 30, footer)
    c.save()


def messy_invoice() -> None:
    _pdf(SAMPLES / "invoice_messy.pdf", [
        ("Helvetica-Bold", 13, ["NORTHWIND INDUSTRIAL SUPPLY CO."]),
        ("Helvetica", 9, ["1200 Harbor Blvd, Suite 400", "Oakland, CA 94607", "United States",
                          "VAT/EIN: 94-3216548"]),
        ("Helvetica-Bold", 16, ["INVOICE"]),
        ("Courier", 9, ["Invoice No.:  inv-2024-0042", "Invoice Date: 12th of Oct, 2024",
                        "Payment Due:  Nov 11 2024", "PO Number:    PO-77812",
                        "Currency: US Dollars ($)"]),
        ("Helvetica-Bold", 9, ["Bill To:"]),
        ("Helvetica", 9, ["Contoso Robotics LLC", "88 Market Street, Floor 3",
                          "San Francisco, CA 94105", "United States", "Tax ID: 47-1182930"]),
        ("Courier", 8, [
            "SKU | Description | Qty | Unit Price | Amount",
            "NW-BOLT-M8 | Hex bolts M8 x 40mm (box of 100) | 4 | $12.50 | $50.00",
            "NW-GRS-01 | Industrial grease, 5 kg tub | 2 | $1,249.50 | $2,499.00",
            "NW-SVC-HR | On-site maintenance labour (hours) | 7.5 | $96.00 | $720.00",
            "NW-FLT-22 | Hydraulic filter cartridge | 12 | $18.75 | $225.00",
        ]),
        ("Courier", 9, ["Subtotal:                 $3,494.00", "Discount (5% loyalty):   ($174.70)",
                        "Sales Tax (8.25%):          $273.84", "Shipping & Handling:         $45.00"]),
        ("Courier-Bold", 10, ["TOTAL DUE:                $3,638.14"]),
        ("Helvetica-Oblique", 8, ["Terms: Net 30. Late payments accrue 1.5% monthly interest.",
                                  "Thank you for your business!  ** Please reference invoice # on remittance **"]),
    ], footer="Page 1 of 1  -  Northwind Industrial Supply Co. - remit to PO Box 1192, Oakland CA")


def golden_invoice() -> None:
    _pdf(SAMPLES / "golden_invoice.pdf", [
        ("Helvetica-Bold", 13, ["ACME OFFICE SUPPLIES GMBH"]),
        ("Helvetica", 9, ["Friedrichstrasse 123", "10117 Berlin", "Germany", "VAT ID: DE811907980"]),
        ("Helvetica-Bold", 16, ["INVOICE"]),
        ("Helvetica", 9, ["Invoice Number: ACME-1001", "Invoice Date: 2024-09-01",
                          "Due Date: 2024-10-01", "Currency: EUR"]),
        ("Helvetica-Bold", 9, ["Bill To:"]),
        ("Helvetica", 9, ["Globex Analytics AG", "Bahnhofstrasse 7", "80335 Munich", "Germany"]),
        ("Helvetica", 9, ["SKU | Description | Qty | Unit Price | Amount",
                          "A4-500 | A4 copy paper, 500 sheets | 10 | 4.50 | 45.00",
                          "PEN-BLK | Black gel pens (12 pack) | 5 | 6.20 | 31.00"]),
        ("Helvetica", 9, ["Subtotal: 76.00", "VAT (19%): 14.44"]),
        ("Helvetica-Bold", 10, ["Total: 90.44"]),
    ], footer="ACME Office Supplies GmbH - Amtsgericht Berlin HRB 000000")


VENDOR_CONTRACT_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>MSA-2025-07 Billing Statement</title>
<style>body{font-family:Georgia,serif} .legal{font-size:9px;color:#666} td{padding:2px 8px}</style>
<script>window.analytics = {track: function(){}};</script></head>
<body>
<div class="banner">CONFIDENTIAL &mdash; Vendor Contract Billing</div>
<h2>Master Services Agreement MSA-2025-07 &mdash; Statement of Charges</h2>
<p class="legal">This statement is issued under the Master Services Agreement dated 3 January 2025
between the parties below. Clause 14.2: invoices are payable within thirty (30) days. Service credits
(Schedule C) are applied as a line-level discount where SLA breaches occurred. Nothing herein amends
the limitation of liability in Clause 22.</p>
<p><b>From:</b></p>
<address>Bitwise Cloud B.V.<br>Herengracht 420<br>1017 BZ Amsterdam<br>Netherlands<br>
VAT number: NL859382741B01</address>
<p><b>Bill to:</b></p>
<address>Fabrikam Logistics GmbH<br>Speicherstadt 12<br>20457 Hamburg<br>Germany<br>
VAT ID: DE298765432</address>
<div class="meta">
  <div>Invoice # BWC/2025/0311</div>
  <div>Invoice Date: 3 March 2025</div>
  <div>Payment due: 2 April 2025</div>
  <div>Purchase Order: PO-FAB-5521</div>
  <div>Currency: EUR (&euro;)</div>
</div>
<table border="1">
  <tr><th>Service</th><th>Qty</th><th>Unit price</th><th>Amount</th></tr>
  <tr><td>Managed Kubernetes platform &ndash; monthly retainer (Feb 2025)</td><td>1</td><td>4.500,00 &euro;</td><td>4.500,00 &euro;</td></tr>
  <tr><td>Additional support hours (Schedule B rate card)</td><td>12,5</td><td>110,00 &euro;</td><td>1.375,00 &euro;</td></tr>
  <tr><td>Data egress beyond committed volume (TB)</td><td>3</td><td>85,00 &euro;</td><td>255,00 &euro;</td></tr>
</table>
<p>Subtotal: 6.130,00 &euro;</p>
<p>VAT 21%: 1.287,30 &euro;</p>
<p><b>Amount due: 7.417,30 &euro;</b></p>
<p class="legal">Reverse-charge does not apply. Bank: NL91 ABNA 0417 1643 00. Questions? billing@example.invalid</p>
</body></html>
"""


def main() -> None:
    SAMPLES.mkdir(exist_ok=True)
    messy_invoice()
    golden_invoice()
    (SAMPLES / "vendor_contract.html").write_text(VENDOR_CONTRACT_HTML, encoding="utf-8")
    print("samples written to", SAMPLES)


if __name__ == "__main__":
    main()
