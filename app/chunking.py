"""
Text chunking utilities for document processing
Supports multiple chunking strategies for optimal embedding generation
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata"""
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any]


class TextChunker:
    """Base class for text chunking strategies"""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target size for each chunk (in characters)
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
        """
        Chunk text into smaller pieces
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of TextChunk objects
        """
        raise NotImplementedError("Subclasses must implement chunk_text")


class RecursiveCharacterChunker(TextChunker):
    """
    Chunker that recursively splits text by different separators
    Tries to keep semantically related text together
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50, 
                 separators: Optional[List[str]] = None):
        """
        Initialize recursive character chunker
        
        Args:
            chunk_size: Target size for each chunk
            chunk_overlap: Overlap between chunks
            separators: List of separators in order of preference (default: paragraph, sentence, word)
        """
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or ["\n\n", "\n", ". ", " | ", " ", ""]
        
    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
        """Chunk text using recursive character splitting"""
        if not text or not text.strip():
            return []
            
        metadata = metadata or {}
        chunks = self._split_text(text, self.separators)
        
        # Create TextChunk objects
        text_chunks = []
        current_pos = 0
        
        for i, chunk_text in enumerate(chunks):
            # Find the position in original text
            start_pos = text.find(chunk_text, current_pos)
            if start_pos == -1:
                start_pos = current_pos
            end_pos = start_pos + len(chunk_text)
            
            text_chunks.append(TextChunk(
                text=chunk_text,
                chunk_index=i,
                start_char=start_pos,
                end_char=end_pos,
                metadata=metadata.copy()
            ))
            
            current_pos = end_pos
            
        logger.debug(f"Created {len(text_chunks)} chunks from text of length {len(text)}")
        return text_chunks
    
    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text by separators"""
        final_chunks = []
        separator = separators[-1]
        new_separators = []
        
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if re.search(re.escape(sep), text):
                separator = sep
                new_separators = separators[i + 1:]
                break
                
        splits = self._split_by_separator(text, separator)
        
        good_splits = []
        for split in splits:
            if len(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if new_separators:
                    good_splits.extend(self._split_text(split, new_separators))
                else:
                    good_splits.extend(self._split_by_length(split))
                    
        return self._merge_splits(good_splits)
    
    def _split_by_separator(self, text: str, separator: str) -> List[str]:
        """Split text by separator"""
        if separator:
            splits = text.split(separator)
            return [s for s in splits if s.strip()]
        else:
            return [text[i:i+1] for i in range(len(text))]
    
    def _split_by_length(self, text: str) -> List[str]:
        """Split text into fixed-length chunks"""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunks.append(text[i:i + self.chunk_size])
        return chunks
    
    def _merge_splits(self, splits: List[str]) -> List[str]:
        """Merge small splits together while respecting chunk_size"""
        merged_chunks = []
        current_chunk = []
        current_length = 0
        
        for split in splits:
            split_length = len(split)
            
            if current_length + split_length > self.chunk_size and current_chunk:
                # Current chunk is full, save it
                merged_chunks.append(" ".join(current_chunk))
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and current_chunk:
                    # Keep last part for overlap
                    overlap_text = " ".join(current_chunk)[-self.chunk_overlap:]
                    current_chunk = [overlap_text, split]
                    current_length = len(overlap_text) + split_length + 1
                else:
                    current_chunk = [split]
                    current_length = split_length
            else:
                current_chunk.append(split)
                current_length += split_length + (1 if current_chunk else 0)
        
        # Add remaining chunk
        if current_chunk:
            merged_chunks.append(" ".join(current_chunk))
            
        return merged_chunks


class SentenceChunker(TextChunker):
    """
    Chunker that splits text by sentences and groups them
    Better for maintaining semantic meaning
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)
        # Simple sentence splitting pattern
        self.sentence_pattern = re.compile(r'(?<=[.!?])\s+')
        
    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
        """Chunk text by sentences"""
        if not text or not text.strip():
            return []
            
        metadata = metadata or {}
        
        # Split into sentences
        sentences = self.sentence_pattern.split(text)
        
        # Group sentences into chunks
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append(" ".join(current_chunk))
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0:
                    overlap_sentences = []
                    overlap_length = 0
                    for s in reversed(current_chunk):
                        if overlap_length + len(s) <= self.chunk_overlap:
                            overlap_sentences.insert(0, s)
                            overlap_length += len(s)
                        else:
                            break
                    current_chunk = overlap_sentences + [sentence]
                    current_length = sum(len(s) for s in current_chunk)
                else:
                    current_chunk = [sentence]
                    current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        # Create TextChunk objects
        text_chunks = []
        current_pos = 0
        
        for i, chunk_text in enumerate(chunks):
            start_pos = text.find(chunk_text, current_pos)
            if start_pos == -1:
                start_pos = current_pos
            end_pos = start_pos + len(chunk_text)
            
            text_chunks.append(TextChunk(
                text=chunk_text,
                chunk_index=i,
                start_char=start_pos,
                end_char=end_pos,
                metadata=metadata.copy()
            ))
            
            current_pos = end_pos
            
        logger.debug(f"Created {len(text_chunks)} chunks from {len(sentences)} sentences")
        return text_chunks


class SemanticChunker(TextChunker):
    """
    Chunker that tries to keep semantically related content together
    Based on field boundaries and natural document structure
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)
        
    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[TextChunk]:
        """Chunk text semantically"""
        if not text or not text.strip():
            return []
            
        metadata = metadata or {}
        
        # Split by semantic separators (field boundaries)
        semantic_separators = [" | ", "\n\n", "\n", ". "]
        chunks = self._split_semantically(text, semantic_separators)
        
        # Create TextChunk objects
        text_chunks = []
        current_pos = 0
        
        for i, chunk_text in enumerate(chunks):
            start_pos = text.find(chunk_text, current_pos)
            if start_pos == -1:
                start_pos = current_pos
            end_pos = start_pos + len(chunk_text)
            
            text_chunks.append(TextChunk(
                text=chunk_text,
                chunk_index=i,
                start_char=start_pos,
                end_char=end_pos,
                metadata=metadata.copy()
            ))
            
            current_pos = end_pos
            
        return text_chunks
    
    def _split_semantically(self, text: str, separators: List[str]) -> List[str]:
        """Split text by semantic boundaries"""
        # Use recursive chunker logic
        recursive_chunker = RecursiveCharacterChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators
        )
        chunks = recursive_chunker._split_text(text, separators)
        return chunks


def get_chunker(strategy: str = "recursive", chunk_size: int = 512, 
                chunk_overlap: int = 50) -> TextChunker:
    """
    Factory function to get a chunker instance
    
    Args:
        strategy: Chunking strategy ("recursive", "sentence", "semantic")
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        
    Returns:
        TextChunker instance
    """
    chunkers = {
        "recursive": RecursiveCharacterChunker,
        "sentence": SentenceChunker,
        "semantic": SemanticChunker
    }
    
    chunker_class = chunkers.get(strategy.lower(), RecursiveCharacterChunker)
    return chunker_class(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

