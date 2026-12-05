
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

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            if end < len(text):

                search_start = start + int(chunk_size * 0.6)

                # Prefer paragraph boundaries
                newline_position = text.rfind(
                    "\n", search_start, end
                )

                # Check different sentence endings
                sentence_positions = [
                    text.rfind(". ", search_start, end),
                    text.rfind("? ", search_start, end),
                    text.rfind("! ", search_start, end)
                ]

                sentence_position = max(sentence_positions)

                # Prefer the latest available boundary
                boundary = max(
                    newline_position,
                    sentence_position
                )

                if boundary > start:
                    end = boundary + 1

                else:
                    # If no sentence boundary exists,
                    # find the last available word boundary
                    space_position = text.rfind(
                        " ", search_start, end
                    )

                    if space_position > start:
                        end = space_position

            chunk_text = text[start:end].strip()

            if chunk_text:

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "page_number": page_number,
                    "text": chunk_text
                })

                chunk_id += 1

            if end >= len(text):
                break

            next_start = end - chunk_overlap

            if next_start <= start:
                raise RuntimeError(
                    "Chunking failed to make progress."
                )

            start = next_start

    return all_chunks
