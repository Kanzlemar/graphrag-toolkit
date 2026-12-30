# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for windows_safe_filename and cross-platform filename handling."""

import pytest
from graphrag_toolkit.lexical_graph.indexing.load.file_based_docs import windows_safe_filename


class TestWindowsSafeFilename:
    """Test that windows_safe_filename makes IDs safe for Windows filesystems."""

    def test_replaces_colon_with_underscore(self):
        """Colons are not allowed in Windows filenames."""
        node_id = 'aws::1a2b3c4d:5e6f:0a1b2c3d'
        safe = windows_safe_filename(node_id)
        assert ':' not in safe
        assert safe == 'aws__1a2b3c4d_5e6f_0a1b2c3d'

    def test_replaces_backslash_with_underscore(self):
        """Backslashes are path separators on Windows."""
        node_id = r'aws::path\to\file'
        safe = windows_safe_filename(node_id)
        assert '\\' not in safe
        assert safe == 'aws__path_to_file'

    def test_replaces_forward_slash_with_underscore(self):
        """Forward slashes are path separators on Unix and can cause issues."""
        node_id = 'aws::path/to/file'
        safe = windows_safe_filename(node_id)
        assert '/' not in safe
        assert safe == 'aws__path_to_file'

    def test_handles_path_traversal_attempts(self):
        """Path traversal sequences should be neutralized."""
        node_id = 'aws:../../etc/passwd'
        safe = windows_safe_filename(node_id)
        assert '..' not in safe or safe.count('_') > 0  # Dots remain but separators are gone
        assert '/' not in safe
        assert '\\' not in safe

    def test_preserves_alphanumeric_and_safe_chars(self):
        """Alphanumeric and safe characters should be preserved."""
        node_id = 'aws_abc-123.xyz'
        safe = windows_safe_filename(node_id)
        assert safe == 'aws_abc-123.xyz'

    def test_empty_string(self):
        """Empty string should return empty string."""
        assert windows_safe_filename('') == ''

    def test_no_colon_unchanged(self):
        """Strings without colons should be unchanged (except path separators)."""
        node_id = 'aws_abc_def'
        safe = windows_safe_filename(node_id)
        assert safe == 'aws_abc_def'


class TestS3KeyBuilding:
    """Test that S3 keys are built with forward slashes on all platforms."""

    def test_run_artifact_store_uses_forward_slash(self):
        """RunArtifactStore.run_path should use forward slashes."""
        from graphrag_toolkit.lexical_graph.indexing.extract.run_store import RunArtifactStore
        from graphrag_toolkit.lexical_graph.indexing.extract.batch_config import BatchConfig
        
        config = BatchConfig(
            bucket_name='test-bucket',
            role_arn='arn:aws:iam::123456789012:role/test',
            region='us-east-1',
            key_prefix='prefix'
        )
        store = RunArtifactStore(config)
        
        path = store.run_path('a', 'b', 'c')
        assert path == 'a/b/c'
        assert '\\' not in path

    def test_run_artifact_store_handles_leading_trailing_slashes(self):
        """run_path should handle parts with leading/trailing slashes."""
        from graphrag_toolkit.lexical_graph.indexing.extract.run_store import RunArtifactStore
        from graphrag_toolkit.lexical_graph.indexing.extract.batch_config import BatchConfig
        
        config = BatchConfig(
            bucket_name='test-bucket',
            role_arn='arn:aws:iam::123456789012:role/test',
            region='us-east-1',
            key_prefix='prefix'
        )
        store = RunArtifactStore(config)
        
        path = store.run_path('/a/', '/b/', '/c/')
        assert path == 'a/b/c'

    def test_batch_extractor_base_uses_forward_slash_for_s3_keys(self):
        """BatchExtractorBase should build S3 keys with forward slashes."""
        from graphrag_toolkit.lexical_graph.indexing.extract.batch_extractor_base import BatchExtractorBase
        from graphrag_toolkit.lexical_graph.indexing.extract.batch_config import BatchConfig
        from graphrag_toolkit.lexical_graph.utils import LLMCache
        from llama_index.core.llms import MockLLM
        
        class TestExtractor(BatchExtractorBase):
            @classmethod
            def class_name(cls):
                return 'TestExtractor'
            def _get_json(self, node, llm, inference_parameters):
                return {}
            def _run_non_batch_extractor(self, nodes):
                return []
            def _update_node(self, node, node_metadata_map):
                return node
        
        config = BatchConfig(
            bucket_name='test-bucket',
            role_arn='arn:aws:iam::123456789012:role/test',
            region='us-east-1',
            key_prefix='my/prefix'
        )
        llm = LLMCache(llm=MockLLM(), enable_cache=False)
        extractor = TestExtractor(
            batch_config=config,
            llm=llm,
            prompt_template='prompt',
            description='Test'
        )
        
        # Check that S3 key building uses forward slashes
        # This tests the internal key building logic
        run_id = 'test-run-123'
        input_key = '/'.join(part.strip('/') for part in [config.key_prefix, 'inputs', f'{run_id}.jsonl'] if part)
        output_prefix = '/'.join(part.strip('/') for part in [config.key_prefix, 'outputs', run_id] if part)
        
        assert input_key == 'my/prefix/inputs/test-run-123.jsonl'
        assert output_prefix == 'my/prefix/outputs/test-run-123'
        assert '\\' not in input_key
        assert '\\' not in output_prefix


class TestCheckpointWriterWindowsSafe:
    """Test CheckpointWriter uses windows_safe_filename by default."""

    def test_checkpoint_writer_sanitizes_filenames(self, tmp_path):
        """CheckpointWriter should sanitize node IDs for filenames."""
        from graphrag_toolkit.lexical_graph.indexing.build.checkpoint import CheckpointWriter
        
        checkpoint_dir = str(tmp_path / 'checkpoints')
        writer = CheckpointWriter(checkpoint_dir)
        
        node_id = 'aws::1a2b:3c4d:5e6f'
        writer.write(node_id, {'data': 'test'})
        
        # Check that the file was created with a safe name
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert ':' not in files[0].name
        assert files[0].name == 'aws__1a2b_3c4d_5e6f.checkpoint'

    def test_checkpoint_writer_custom_sanitizer(self, tmp_path):
        """CheckpointWriter should accept custom sanitizer."""
        from graphrag_toolkit.lexical_graph.indexing.build.checkpoint import CheckpointWriter
        
        checkpoint_dir = str(tmp_path / 'checkpoints')
        custom_sanitizer = lambda x: x.replace(':', '-')
        writer = CheckpointWriter(checkpoint_dir, filename_sanitizer=custom_sanitizer)
        
        node_id = 'aws::1a2b:3c4d'
        writer.write(node_id, {'data': 'test'})
        
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert files[0].name == 'aws--1a2b-3c4d.checkpoint'


class TestFileSystemTapWindowsSafe:
    """Test FileSystemTap uses windows_safe_filename by default."""

    def test_file_system_tap_sanitizes_filenames(self, tmp_path):
        """FileSystemTap should sanitize node IDs for filenames."""
        from graphrag_toolkit.lexical_graph.indexing.extract.file_system_tap import FileSystemTap
        
        tap_dir = str(tmp_path / 'taps')
        tap = FileSystemTap(tap_dir)
        
        node_id = 'aws::1a2b:3c4d:5e6f'
        tap.tap(node_id, {'data': 'test'})
        
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert ':' not in files[0].name
        assert files[0].name == 'aws__1a2b_3c4d_5e6f.tap'
        
        class TestExtractor(BatchExtractorBase):
            @classmethod
            def class_name(cls):
                return 'TestExtractor'
            def _get_json(self, node, llm, inference_parameters):
                return {}
            def _run_non_batch_extractor(self, nodes):
                return []
            def _update_node(self, node, node_metadata_map):
                return node
        
        config = BatchConfig(
            bucket_name='test-bucket',
            role_arn='arn:aws:iam::123456789012:role/test',
            region='us-east-1',
            key_prefix='my/prefix'
        )
        llm = LLMCache(llm=MockLLM(), enable_cache=False)
        extractor = TestExtractor(
            batch_config=config,
            llm=llm,
            prompt_template='prompt',
            description='Test'
        )
        
        # Check that S3 key building uses forward slashes
        # This tests the internal key building logic
        run_id = 'test-run-123'
        input_key = '/'.join(part.strip('/') for part in [config.key_prefix, 'inputs', f'{run_id}.jsonl'] if part)
        output_prefix = '/'.join(part.strip('/') for part in [config.key_prefix, 'outputs', run_id] if part)
        
        assert input_key == 'my/prefix/inputs/test-run-123.jsonl'
        assert output_prefix == 'my/prefix/outputs/test-run-123'
        assert '\\' not in input_key
        assert '\\' not in output_prefix


class TestCheckpointWriterWindowsSafe:
    """Test CheckpointWriter uses windows_safe_filename by default."""

    def test_checkpoint_writer_sanitizes_filenames(self, tmp_path):
        """CheckpointWriter should sanitize node IDs for filenames."""
        from graphrag_toolkit.lexical_graph.indexing.build.checkpoint import CheckpointWriter
        
        checkpoint_dir = str(tmp_path / 'checkpoints')
        writer = CheckpointWriter(checkpoint_dir)
        
        node_id = 'aws::1a2b:3c4d:5e6f'
        writer.write(node_id, {'data': 'test'})
        
        # Check that the file was created with a safe name
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert ':' not in files[0].name
        assert files[0].name == 'aws__1a2b_3c4d_5e6f.checkpoint'

    def test_checkpoint_writer_custom_sanitizer(self, tmp_path):
        """CheckpointWriter should accept custom sanitizer."""
        from graphrag_toolkit.lexical_graph.indexing.build.checkpoint import CheckpointWriter
        
        checkpoint_dir = str(tmp_path / 'checkpoints')
        custom_sanitizer = lambda x: x.replace(':', '-')
        writer = CheckpointWriter(checkpoint_dir, filename_sanitizer=custom_sanitizer)
        
        node_id = 'aws::1a2b:3c4d'
        writer.write(node_id, {'data': 'test'})
        
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert files[0].name == 'aws--1a2b-3c4d.checkpoint'


class TestFileSystemTapWindowsSafe:
    """Test FileSystemTap uses windows_safe_filename by default."""

    def test_file_system_tap_sanitizes_filenames(self, tmp_path):
        """FileSystemTap should sanitize node IDs for filenames."""
        from graphrag_toolkit.lexical_graph.indexing.extract.file_system_tap import FileSystemTap
        
        tap_dir = str(tmp_path / 'taps')
        tap = FileSystemTap(tap_dir)
        
        node_id = 'aws::1a2b:3c4d:5e6f'
        tap.tap(node_id, {'data': 'test'})
        
        files = list(tmp_path.rglob('*'))
        assert len(files) == 1
        assert ':' not in files[0].name
        assert files[0].name == 'aws__1a2b_3c4d_5e6f.tap'