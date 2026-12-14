"""Build the Lab 2 domain PDF used for local ingestion and evaluation.

The document is a short UPI payments handbook compiled from public NPCI/RBI
facts. It intentionally contains:
  - normal text pages,
  - two pages with ruled tables,
  - two image-only pages (the "scanned" pages).

Run from the project root:
    python scripts/make_domain_pdf.py
"""

from __future__ import annotations

from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "UPI_Payments_Handbook.pdf"

PAGE_W, PAGE_H = 595, 842
MARGIN = 54
BODY_SIZE = 10.5
LINE = 15


def _text_page(doc: fitz.Document, title: str, paragraphs: list[str]) -> None:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_textbox(
        fitz.Rect(MARGIN, MARGIN, PAGE_W - MARGIN, MARGIN + 40),
        title,
        fontname="hebo",
        fontsize=16,
        color=(0, 0, 0),
    )
    y = MARGIN + 52
    for para in paragraphs:
        rect = fitz.Rect(MARGIN, y, PAGE_W - MARGIN, PAGE_H - MARGIN)
        unused = page.insert_textbox(
            rect,
            para,
            fontname="helv",
            fontsize=BODY_SIZE,
            lineheight=LINE / BODY_SIZE,
            color=(0, 0, 0),
            align=fitz.TEXT_ALIGN_LEFT,
        )
        if unused < 0:
            raise RuntimeError(f"Text overflow on page '{title}'")
        y += (rect.height - unused) + 18
    page.insert_textbox(
        fitz.Rect(MARGIN, PAGE_H - 40, PAGE_W - MARGIN, PAGE_H - 20),
        f"UPI Payments Handbook | Page {doc.page_count}",
        fontname="helv",
        fontsize=8,
        color=(0.35, 0.35, 0.35),
        align=fitz.TEXT_ALIGN_CENTER,
    )


def _table_page(
    doc: fitz.Document,
    title: str,
    intro: str,
    tables: list[tuple[str, list[list[str]]]],
) -> None:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_textbox(
        fitz.Rect(MARGIN, MARGIN, PAGE_W - MARGIN, MARGIN + 40),
        title,
        fontname="hebo",
        fontsize=16,
        color=(0, 0, 0),
    )
    y = MARGIN + 50
    used = page.insert_textbox(
        fitz.Rect(MARGIN, y, PAGE_W - MARGIN, y + 80),
        intro,
        fontname="helv",
        fontsize=BODY_SIZE,
        lineheight=LINE / BODY_SIZE,
        color=(0, 0, 0),
    )
    y += (80 - used if used >= 0 else 80) + 18

    for caption, rows in tables:
        page.insert_textbox(
            fitz.Rect(MARGIN, y, PAGE_W - MARGIN, y + 24),
            caption,
            fontname="hebo",
            fontsize=11,
            color=(0, 0, 0),
        )
        y += 24
        n_cols = len(rows[0])
        col_w = (PAGE_W - 2 * MARGIN) / n_cols
        row_h = 34
        table_top = y
        table_h = row_h * len(rows)

        for r in range(len(rows) + 1):
            yy = table_top + r * row_h
            page.draw_line(
                fitz.Point(MARGIN, yy),
                fitz.Point(PAGE_W - MARGIN, yy),
                color=(0, 0, 0),
                width=0.9,
            )
        for c in range(n_cols + 1):
            xx = MARGIN + c * col_w
            page.draw_line(
                fitz.Point(xx, table_top),
                fitz.Point(xx, table_top + table_h),
                color=(0, 0, 0),
                width=0.9,
            )

        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                cell_rect = fitz.Rect(
                    MARGIN + c * col_w + 5,
                    table_top + r * row_h + 4,
                    MARGIN + (c + 1) * col_w - 5,
                    table_top + (r + 1) * row_h - 4,
                )
                page.insert_textbox(
                    cell_rect,
                    cell,
                    fontname="hebo" if r == 0 else "helv",
                    fontsize=9,
                    lineheight=1.1,
                    color=(0, 0, 0),
                    align=fitz.TEXT_ALIGN_LEFT,
                )
        y = table_top + table_h + 28

    page.insert_textbox(
        fitz.Rect(MARGIN, PAGE_H - 40, PAGE_W - MARGIN, PAGE_H - 20),
        f"UPI Payments Handbook | Page {doc.page_count}",
        fontname="helv",
        fontsize=8,
        color=(0.35, 0.35, 0.35),
        align=fitz.TEXT_ALIGN_CENTER,
    )


def _scan_page(doc: fitz.Document, title: str, lines: list[str]) -> None:
    temp = fitz.open()
    page = temp.new_page(width=PAGE_W, height=PAGE_H)
    page.draw_rect(
        fitz.Rect(30, 30, PAGE_W - 30, PAGE_H - 30),
        color=(0.25, 0.25, 0.25),
        width=1.2,
    )
    page.insert_textbox(
        fitz.Rect(60, 60, PAGE_W - 60, 100),
        title,
        fontname="hebo",
        fontsize=15,
        color=(0, 0, 0),
    )
    y = 110
    for line in lines:
        rect = fitz.Rect(60, y, PAGE_W - 60, y + 120)
        unused = page.insert_textbox(
            rect,
            line,
            fontname="helv",
            fontsize=11,
            lineheight=1.35,
            color=(0, 0, 0),
        )
        if unused < 0:
            raise RuntimeError(f"Scan text overflow on '{title}'")
        y += (rect.height - unused) + 8

    pix = page.get_pixmap(dpi=150)
    png = pix.tobytes("jpeg", jpg_quality=85)
    temp.close()

    out = doc.new_page(width=PAGE_W, height=PAGE_H)
    out.insert_image(fitz.Rect(0, 0, PAGE_W, PAGE_H), stream=png)


def main() -> None:
    doc = fitz.open()

    _text_page(
        doc,
        "1. Overview of UPI",
        [
            "The Unified Payments Interface (UPI) is a real-time payment system "
            "developed by the National Payments Corporation of India (NPCI). It "
            "was launched in 2016 and is regulated by the Reserve Bank of India "
            "(RBI). UPI lets a customer send money instantly, 24 hours a day, "
            "seven days a week, using a Virtual Payment Address (VPA) such as "
            "name@bank.",
            "Unlike card payments, UPI does not require the payer to enter card "
            "details. The payer approves the payment with a UPI PIN inside a "
            "Payment Service Provider (PSP) app. NPCI operates the central switch "
            "that routes messages between the remitter bank and the beneficiary "
            "bank.",
            "UPI supports person-to-person (P2P) and person-to-merchant (P2M) "
            "payments. It is available through all major Indian banks and through "
            "PSP apps such as PhonePe, Google Pay, and Paytm.",
        ],
    )

    _text_page(
        doc,
        "2. How a UPI payment works",
        [
            "The payer opens a PSP app and chooses the payee by entering a VPA, "
            "scanning a QR code, or selecting a saved contact. The app displays "
            "the registered payee name so the payer can check it before paying.",
            "The payer enters the amount and approves the payment with the UPI "
            "PIN. The remitter bank then debits the payer account. NPCI routes the "
            "message to the beneficiary bank, which credits the payee account. "
            "Both sides receive a confirmation.",
            "Every successful UPI payment carries a Unique Transaction Reference "
            "(UTR). The UTR is a 12-digit reference number that appears in the "
            "transaction details and is used when raising a complaint. If the "
            "beneficiary bank cannot credit the payee, the transaction is treated "
            "as failed and the amount is returned to the payer.",
        ],
    )

    _table_page(
        doc,
        "3. UPI transaction limits",
        "The table below lists the main transaction limits that apply to UPI "
        "payments in India. Banks may apply lower limits for a customer account.",
        [
            (
                "Table 3.1: UPI limits by payment category",
                [
                    ["Category", "Per-transaction limit", "Notes"],
                    [
                        "Standard P2P and P2M",
                        "Rs 1,00,000",
                        "Most everyday payments",
                    ],
                    [
                        "Capital markets, insurance, collections",
                        "Rs 2,00,000 to Rs 5,00,000",
                        "Subject to RBI category rules",
                    ],
                    [
                        "IPO and ASBA applications",
                        "Rs 5,00,000",
                        "RBI permitted limit",
                    ],
                    [
                        "UPI Lite",
                        "Rs 1,000",
                        "Small-value, no PIN at payment",
                    ],
                ],
            ),
        ],
    )

    _table_page(
        doc,
        "4. Ecosystem roles and charges",
        "UPI connects banks, apps, the central switch, and merchants. The first "
        "table shows the role of each participant. The second table summarizes "
        "the charges that apply to customers and merchants.",
        [
            (
                "Table 4.1: Roles in the UPI ecosystem",
                [
                    ["Role", "Example", "Responsibility"],
                    ["Remitter bank", "Payer's bank", "Debits the payer account"],
                    [
                        "Beneficiary bank",
                        "Payee's bank",
                        "Credits the payee account",
                    ],
                    [
                        "PSP app",
                        "PhonePe, Google Pay, Paytm",
                        "Provides the app and VPA",
                    ],
                    ["NPCI", "UPI switch", "Routes and settles messages"],
                    [
                        "Merchant",
                        "Online or offline store",
                        "Receives the payment",
                    ],
                ],
            ),
            (
                "Table 4.2: UPI charges",
                [
                    ["Payment type", "Charge", "Notes"],
                    ["Person-to-person (P2P)", "Free", "No MDR"],
                    [
                        "Person-to-merchant (P2M)",
                        "Zero MDR",
                        "RBI mandate; merchants are not charged MDR",
                    ],
                    ["UPI Lite", "No charge", "As per the issuer bank"],
                ],
            ),
        ],
    )

    _scan_page(
        doc,
        "UPI HELP NOTICE: FAILED TRANSACTIONS AND REFUNDS",
        [
            "If your account is debited and the beneficiary account is not "
            "credited, the transaction is treated as a failed transaction. Raise "
            "a complaint in your PSP app or call your bank. Provide the 12-digit "
            "UTR shown in the transaction details.",
            "The bank must auto-reverse the debited amount within 48 hours. If the "
            "refund is delayed beyond 48 hours, the bank must pay compensation of "
            "Rs 100 per day for the delay. Keep the complaint reference until the "
            "refund is received.",
            "Never share your UPI PIN with anyone. A genuine bank or PSP employee "
            "will never ask for your PIN, OTP, or password.",
        ],
    )

    _scan_page(
        doc,
        "RBI SAFETY NOTICE: PROTECT YOURSELF FROM UPI FRAUD",
        [
            "1. Never approve a collect request unless you know the sender and the "
            "amount.",
            "2. Never share your UPI PIN. The PIN is needed only to send money, "
            "never to receive money.",
            "3. Report fraud immediately by calling the national cybercrime "
            "helpline 1930.",
            "4. If you suspect a fraudulent debit, notify your bank at once so the "
            "account can be frozen.",
            "5. Check the payee name shown by your app before entering the PIN.",
            "Remember: receiving money does not require a PIN.",
        ],
    )

    _text_page(
        doc,
        "5. Charges, refunds, and complaint timelines",
        [
            "Person-to-person UPI transfers are free for customers. Person-to-"
            "merchant UPI payments carry zero MDR under the RBI mandate, so a "
            "merchant must not be charged MDR for accepting UPI.",
            "When a UPI transaction fails after the payer account is debited, the "
            "bank must auto-reverse the amount within 48 hours. If the refund is "
            "delayed beyond 48 hours, the customer is entitled to compensation of "
            "Rs 100 per day for the delay.",
            "If a complaint is not resolved by the bank, the customer can escalate "
            "it to the RBI Banking Ombudsman. Keep the UTR and the complaint "
            "reference ready when escalating.",
        ],
    )

    _text_page(
        doc,
        "6. Glossary of UPI terms",
        [
            "VPA: Virtual Payment Address, an identifier such as name@bank that is "
            "used to send and receive UPI payments.",
            "PSP: Payment Service Provider, the app or bank that offers UPI "
            "payments to the customer.",
            "UTR: Unique Transaction Reference, the 12-digit number that identifies "
            "a UPI transaction.",
            "Collect request: a request sent by a payee asking the payer to approve "
            "a payment. The payer should approve it only when the payee and amount "
            "are known.",
            "UPI Lite: an on-device wallet for small-value payments that does not "
            "require a PIN at the time of payment.",
            "MDR: Merchant Discount Rate, the fee a merchant pays to accept a "
            "digital payment. UPI P2M payments have zero MDR.",
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    doc.close()
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, 8 pages)")


if __name__ == "__main__":
    main()
