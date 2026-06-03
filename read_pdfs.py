import fitz
import pdfplumber


# ============================================================
# TABLE VALIDATION
# ============================================================

def is_real_table(table):

    if not table:
        return False

    cleaned_rows = []

    for row in table:

        row = [
            str(cell).strip() if cell else ""
            for cell in row
        ]

        if any(cell for cell in row):
            cleaned_rows.append(row)

    if len(cleaned_rows) < 2:
        return False

    col_counts = [len(row) for row in cleaned_rows]

    dominant_cols = max(
        set(col_counts),
        key=col_counts.count
    )

    if dominant_cols < 2:
        return False

    multi_col_rows = 0

    for row in cleaned_rows:

        populated_cols = sum(
            1
            for cell in row
            if cell
        )

        if populated_cols >= 2:
            multi_col_rows += 1

    return multi_col_rows >= 2


# ============================================================
# TABLE -> MARKDOWN
# ============================================================

def table_to_markdown(table):

    markdown_rows = []

    for row in table:

        row = [
            str(cell).strip() if cell else ""
            for cell in row
        ]

        markdown_rows.append(row)

    header = markdown_rows[0]
    body = markdown_rows[1:]

    md = "| " + " | ".join(header) + " |\n"
    md += "|" + "|".join(["---"] * len(header)) + "|\n"

    for row in body:

        md += "| " + " | ".join(row) + " |\n"

    return md


# ============================================================
# BBOX OVERLAP
# ============================================================

def overlaps(box1, box2):

    x0, y0, x1, y1 = box1
    X0, Y0, X1, Y1 = box2

    return not (
        x1 < X0
        or X1 < x0
        or y1 < Y0
        or Y1 < y0
    )


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_structure(pdf_path):

    doc = fitz.open(pdf_path)

    pages = []

    with pdfplumber.open(pdf_path) as plumber_pdf:

        for page_num, (fitz_page, plumber_page) in enumerate(
            zip(doc, plumber_pdf.pages),
            start=1
        ):

            page_blocks = []

            # ==================================================
            # TABLES
            # ==================================================

            table_blocks = []

            try:

                tables = plumber_page.find_tables()

                for table_obj in tables:

                    table = table_obj.extract()

                    if not is_real_table(table):
                        continue

                    bbox = table_obj.bbox

                    table_blocks.append(
                        {
                            "type": "table",
                            "bbox": bbox,
                            "content": table_to_markdown(table)
                        }
                    )

            except Exception:
                pass

            # ==================================================
            # TEXT BLOCKS
            # ==================================================

            text_blocks = fitz_page.get_text("blocks")

            for block in text_blocks:

                x0, y0, x1, y1, text, *_ = block

                text = text.strip()

                if len(text) < 50:
                    continue

                block_bbox = (
                    x0,
                    y0,
                    x1,
                    y1
                )

                # ----------------------------------------------
                # Skip text that overlaps tables
                # ----------------------------------------------

                inside_table = False

                for table_block in table_blocks:

                    if overlaps(
                        block_bbox,
                        table_block["bbox"]
                    ):
                        inside_table = True
                        break

                if inside_table:
                    continue

                page_blocks.append(
                    {
                        "type": "paragraph",
                        "bbox": block_bbox,
                        "content": text
                    }
                )

            # ==================================================
            # ADD TABLES
            # ==================================================

            page_blocks.extend(table_blocks)

            # ==================================================
            # SORT BY Y POSITION
            # ==================================================

            page_blocks.sort(
                key=lambda x: x["bbox"][1]
            )

            # ==================================================
            # REMOVE BBOX FROM FINAL OUTPUT
            # ==================================================

            final_blocks = []

            for block in page_blocks:

                final_blocks.append(
                    {
                        "type": block["type"],
                        "content": block["content"]
                    }
                )

            pages.append(
                {
                    "page_no": page_num,
                    "blocks": final_blocks
                }
            )

    return pages