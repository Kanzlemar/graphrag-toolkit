# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""File system tap for debugging extraction pipeline."""

import os
import pickle
from typing import Any, Callable, Optional

from graphrag_toolkit.lexical_graph.indexing.load.file_based_docs import windows_safe_filename


class FileSystemTap:
    """Write tap data for nodes during extraction."""

    def __init__(self, tap_dir: str, filename_sanitizer: Optional[Callable[[str], str]] = None):
        """Initialize FileSystemTap.
        
        Args:
            tap_dir: Directory to write tap files to
            filename_sanitizer: Optional function to sanitize filenames for the filesystem.
                              Defaults to windows_safe_filename for cross-platform compatibility.
        """
        self.tap_dir = tap_dir
        self.filename_sanitizer = filename_sanitizer or windows_safe_filename
        os.makedirs(tap_dir, exist_ok=True)

    def tap(self, node_id: str, data: Any) -> None:
        """Write tap data for a node."""
        safe_node_id = self.filename_sanitizer(node_id)
        tap_file = os.path.join(self.tap_dir, f"{safe_node_id}.tap")
        
        with open(tap_file, 'wb') as f:
            pickle.dump(data, f)
        (raw_sources_dir, chunks_dir, sources_dir) = self._prepare_output_directories(resolved_output_dir, subdirectory_name, clean)

        self.raw_sources_dir = raw_sources_dir
        self.chunks_dir = chunks_dir
        self.sources_dir = sources_dir

    def handle_input_docs(self, docs:Iterable[SourceDocument]) -> Iterable[SourceDocument]:
        """
        Processes a collection of source documents, saving their raw textual content and JSON representation
        to specific directories if they contain a reference node.

        Args:
            docs (Iterable[SourceDocument]): A collection of source documents to be processed. Each document
                may contain a reference node used to extract the document's content and convert it to a JSON
                format.

        Returns:
            Iterable[SourceDocument]: The original collection of source documents after processing.
        """
        for doc in docs:
            if doc.refNode and isinstance(doc.refNode, Document):
                ref_node = doc.refNode
                validate_id_segment(ref_node.doc_id, 'doc_id')
                raw_source_output_path = join(self.raw_sources_dir, ref_node.doc_id)
                source_output_path = join(self.sources_dir, f'{ref_node.doc_id}.json')
                with open(raw_source_output_path, 'w') as f:
                    f.write(ref_node.text)
                with open(source_output_path, 'w') as f:
                    f.write(ref_node.to_json())
        return docs
    
    def handle_output_doc(self, doc:SourceDocument) -> SourceDocument:
        """
        Handles the processing and storage of output documents by writing each node's
        data into a separate JSON file in the designated chunks directory.

        Args:
            doc (SourceDocument): The source document containing nodes to process
                and store.

        Returns:
            SourceDocument: The same source document passed to the function,
                unmodified.
        """
        for node in doc.nodes:
            validate_id_segment(node.node_id, 'node_id')
            chunk_output_path = join(self.chunks_dir, f'{node.node_id}.json')
            with open(chunk_output_path, 'w') as f:
                json.dump(node.to_dict(), f, indent=4)
        return doc    
        
    def _prepare_output_directories(self, output_dir, subdirectory_name, clean):
        """
        Prepares and organizes the output directories for processing data. The method
        creates the necessary directory structure under the provided output
        directory and an optional subdirectory name. If the `clean` parameter is set
        to True, it removes any existing directories and their contents before
        recreating them.

        Args:
            output_dir: The base output directory where the structure will be created.
            subdirectory_name: The name of the subdirectory under the output directory.
            clean: Indicates whether to delete existing directories before creating new ones.

        Returns:
            A tuple containing paths to the raw sources directory, chunks directory,
            and sources directory respectively.
        """
        raw_sources_dir = join(output_dir, 'extracted', subdirectory_name, 'raw')
        chunks_dir = join(output_dir, 'extracted', subdirectory_name, 'chunks')
        sources_dir = join(output_dir, 'extracted', subdirectory_name, 'sources')

        logger.debug(f'Preparing output directories [subdirectory_name: {subdirectory_name}, raw_sources_dir: {raw_sources_dir}, chunks_dir: {chunks_dir}, sources_dir: {sources_dir}, clean: {clean}]')
        
        if clean:
            if os.path.exists(raw_sources_dir):
                shutil.rmtree(raw_sources_dir)
            if os.path.exists(chunks_dir):
                shutil.rmtree(chunks_dir)
            if os.path.exists(sources_dir):
                shutil.rmtree(sources_dir)
        
        if not os.path.exists(raw_sources_dir):
            os.makedirs(raw_sources_dir)
        if not os.path.exists(chunks_dir):
            os.makedirs(chunks_dir)
        if not os.path.exists(sources_dir):
            os.makedirs(sources_dir)
  
        return (raw_sources_dir, chunks_dir, sources_dir)
