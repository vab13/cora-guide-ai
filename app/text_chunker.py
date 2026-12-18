
import re


def chunk_documents(documents, chunk_size=500, chunk_overlap=100):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    all_chunks = []
    chunk_id = 1

    for document in documents:

        text = document["text"].strip()
        page_number = document["page_number"]

        if not text:
            continue

        # STEP 1: Separate normal text and numbered lists
        lines = text.splitlines()

        units = []
        normal_text = []
        numbered_items = []

        def flush_normal_text():
            if normal_text:
                units.append(" ".join(normal_text).strip())
                normal_text.clear()

        def flush_numbered_list():
            if numbered_items:
                units.append(" ".join(numbered_items).strip())
                numbered_items.clear()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            # Detect numbered list items: 1. , 2. , 3. etc.
            is_list_item = re.match(r"^\d+[.)]\s+", line)

            # Detect section headings such as 2.1 or 2.2
            is_section_heading = re.match(
                r"^\d+\.\d+\s+", line
            )

            if is_section_heading:

                flush_numbered_list()
                flush_normal_text()
                units.append(line)

            elif is_list_item:

                flush_normal_text()
                numbered_items.append(line)

            elif numbered_items:

                # Add wrapped text to the current list item
                numbered_items[-1] += " " + line

            else:

                normal_text.append(line)

        flush_numbered_list()
        flush_normal_text()


        # STEP 2: Create chunks from the extracted units

        current_chunk = ""

        def save_chunk(chunk_text):

            nonlocal chunk_id

            chunk_text = chunk_text.strip()

            if chunk_text:
                all_chunks.append({
                    "chunk_id": chunk_id,
                    "page_number": page_number,
                    "text": chunk_text
                })

                chunk_id += 1

        for unit in units:

            is_numbered_list = bool(
                re.match(r"^\d+[.)]\s+", unit)
            )

            # Preserve numbered lists as complete units
            if is_numbered_list and len(unit) > chunk_size:

                if current_chunk:
                    save_chunk(current_chunk)
                    current_chunk = ""

                save_chunk(unit)
                continue

            # Split long ordinary text into smaller chunks
            if len(unit) > chunk_size:

                if current_chunk:
                    save_chunk(current_chunk)
                    current_chunk = ""

                start = 0

                while start < len(unit):

                    end = min(start + chunk_size, len(unit))

                    if end < len(unit):
                        space_position = unit.rfind(
                            " ", start, end
                        )

                        if space_position > start:
                            end = space_position

                    part = unit[start:end].strip()

                    if part:
                        save_chunk(part)

                    if end >= len(unit):
                        break

                    start = end - chunk_overlap

                continue

            # Add the next unit if it fits
            if not current_chunk:

                current_chunk = unit

            elif len(current_chunk) + len(unit) + 1 <= chunk_size:

                current_chunk += " " + unit

            else:

                save_chunk(current_chunk)

                overlap_text = current_chunk[-chunk_overlap:]

                current_chunk = overlap_text + " " + unit

        if current_chunk:
            save_chunk(current_chunk)

    return all_chunks
