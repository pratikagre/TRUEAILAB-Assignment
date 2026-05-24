import re

def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 150) -> list[str]:
    """
    Splits text into chunks of roughly chunk_size characters with a chunk_overlap.
    Tries to split at natural boundaries like paragraph endings or sentence endings.
    """
    if not text:
        return []
    
    # If the text is smaller than the chunk size, return it as a single chunk
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    
    # Split text into paragraphs first (usually double newline or single newline)
    paragraphs = re.split(r'\n\n+|\n', text)
    
    current_chunk = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
            
        # If a single paragraph is larger than chunk_size, we split it by sentences
        if len(paragraph) > chunk_size:
            # If we have accumulated previous paragraphs, flush them first
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
                
            # Split the long paragraph into sentences
            sentences = re.split(r'(?<=[.!?])\s+', paragraph)
            for sentence in sentences:
                if len(sentence) > chunk_size:
                    # If even a single sentence is too long, we hard split it by character limit
                    words = sentence.split(' ')
                    temp_chunk = []
                    temp_len = 0
                    for word in words:
                        if temp_len + len(word) + 1 > chunk_size:
                            chunks.append(" ".join(temp_chunk))
                            # Keep overlap
                            overlap_words = temp_chunk[-5:] if len(temp_chunk) > 5 else temp_chunk
                            temp_chunk = list(overlap_words) + [word]
                            temp_len = sum(len(w) + 1 for w in temp_chunk)
                        else:
                            temp_chunk.append(word)
                            temp_len += len(word) + 1
                    if temp_chunk:
                        chunks.append(" ".join(temp_chunk))
                else:
                    if current_length + len(sentence) + 1 > chunk_size:
                        chunks.append(" ".join(current_chunk))
                        # Simple overlap by keeping last elements
                        current_chunk = [sentence]
                        current_length = len(sentence)
                    else:
                        current_chunk.append(sentence)
                        current_length += len(sentence) + 1
        else:
            # Paragraph fits, check if adding it exceeds chunk_size
            if current_length + len(paragraph) + 1 > chunk_size:
                chunks.append(" ".join(current_chunk))
                # Create next chunk starting with some overlap if possible
                overlap_text = []
                if current_chunk:
                    # Take the last paragraph or last few sentences as overlap
                    last_block = current_chunk[-1]
                    if len(last_block) < chunk_overlap:
                        overlap_text.append(last_block)
                
                current_chunk = overlap_text + [paragraph]
                current_length = sum(len(x) + 1 for x in current_chunk)
            else:
                current_chunk.append(paragraph)
                current_length += len(paragraph) + 1
                
    # Add any remaining text
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks
