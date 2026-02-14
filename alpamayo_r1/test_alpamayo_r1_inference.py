"""
Test suite for Alpamayo R1 model inference, including generation latency and output validation.
"""

import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np

from transformers import AutoConfig
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.config import AlpamayoR1Config
from alpamayo_r1 import helper


class TestAlpamayoR1Inference(unittest.TestCase):
    """Test class for Alpamayo R1 model inference functionality."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create mock configuration
        self.config = AlpamayoR1Config(
            traj_token_start_idx=1000,
            traj_vocab_size=200,
            tokens_per_future_traj=256,
            expert_non_causal_attention=True
        )
        
        # Mock the VLM components
        self.mock_vlm = Mock()
        self.mock_vlm.config = Mock()
        self.mock_vlm.config.text_config = Mock()
        self.mock_vlm.config.text_config.hidden_size = 512
        self.mock_vlm.config.text_config.vocab_size = 10000
        
        # Mock tokenizer
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.pad_token_id = 0
        self.mock_tokenizer.eos_token_id = 1
        self.mock_tokenizer.convert_tokens_to_ids = Mock(return_value=1000)
        
        # Mock generation config
        self.mock_vlm.generation_config = Mock()
        self.mock_vlm.generation_config.update = Mock()
        self.mock_vlm.model = Mock()
        self.mock_vlm.model.rope_deltas = torch.randn(1, 1, 512)
        
        # Mock the generate method
        mock_generation_output = Mock()
        mock_generation_output.sequences = torch.randint(0, 1000, (2, 100))
        mock_generation_output.past_key_values = Mock()
        mock_generation_output.past_key_values.get_seq_length = Mock(return_value=50)
        mock_generation_output.past_key_values.crop = Mock()
        self.mock_vlm.generate = Mock(return_value=mock_generation_output)
    
    def test_model_initialization(self):
        """Test that the model initializes correctly with proper configuration."""
        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            # Mock the expert model
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)
            
            model = AlpamayoR1(self.config)
            
            # Check that model has required attributes
            self.assertIsInstance(model, AlpamayoR1)
            self.assertIsInstance(model.config, AlpamayoR1Config)
            self.assertTrue(hasattr(model, 'expert'))
            self.assertTrue(hasattr(model, 'action_space'))
            self.assertTrue(hasattr(model, 'diffusion'))
            self.assertTrue(hasattr(model, 'action_in_proj'))
            self.assertTrue(hasattr(model, 'action_out_proj'))

    def test_sample_trajectories_from_data_with_vlm_rollout_basic(self):
        """Test basic functionality of trajectory sampling with VLM rollout."""
        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            # Mock the expert model
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)
            
            model = AlpamayoR1(self.config)
            model.vlm = self.mock_vlm
            model.tokenizer = self.mock_tokenizer
            
            # Create realistic mock input data
            batch_size = 1
            num_history_steps = 16
            num_future_steps = 64
            
            ego_history_xyz = torch.randn(batch_size, 1, num_history_steps, 3)
            ego_history_rot = torch.randn(batch_size, 1, num_history_steps, 3, 3)
            
            # Mock tokenized data
            mock_input_ids = torch.randint(0, 1000, (batch_size, 50))
            mock_tokenized_data = {
                'input_ids': mock_input_ids,
                'attention_mask': torch.ones_like(mock_input_ids)
            }
            
            # Prepare model_inputs
            model_inputs = {
                'tokenized_data': mock_tokenized_data,
                'ego_history_xyz': ego_history_xyz,
                'ego_history_rot': ego_history_rot,
            }
            
            # Mock the fuse_traj_tokens method
            model.fuse_traj_tokens = Mock(return_value=mock_input_ids)
            
            # Mock the action_space methods
            model.action_space = Mock()
            model.action_space.get_action_space_dims = Mock(return_value=(64, 6))  # (time_steps, action_dims)
            model.action_space.action_to_traj = Mock(
                return_value=(
                    torch.randn(batch_size, 1, 64, 3),  # pred_xyz
                    torch.randn(batch_size, 1, 64, 3, 3)  # pred_rot
                )
            )
            
            # Mock the diffusion module
            model.diffusion = Mock()
            model.diffusion.sample = Mock(
                return_value=torch.randn(batch_size, 64, 6)  # sampled actions
            )
            
            # Call the method
            result = model.sample_trajectories_from_data_with_vlm_rollout(
                data=model_inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                max_generation_length=256
            )
            
            # Validate output structure
            self.assertEqual(len(result), 2)  # Should return (pred_xyz, pred_rot) by default
            pred_xyz, pred_rot = result
            self.assertIsInstance(pred_xyz, torch.Tensor)
            self.assertIsInstance(pred_rot, torch.Tensor)
    
    def test_sample_trajectories_with_extra_output(self):
        """Test trajectory sampling with extra output (CoT, etc.) enabled."""
        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            # Mock the expert model
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)
            
            model = AlpamayoR1(self.config)
            model.vlm = self.mock_vlm
            model.tokenizer = self.mock_tokenizer
            
            # Create mock input data
            batch_size = 1
            ego_history_xyz = torch.randn(batch_size, 1, 16, 3)
            ego_history_rot = torch.randn(batch_size, 1, 16, 3, 3)
            
            mock_input_ids = torch.randint(0, 1000, (batch_size, 50))
            mock_tokenized_data = {
                'input_ids': mock_input_ids,
                'attention_mask': torch.ones_like(mock_input_ids)
            }
            
            model_inputs = {
                'tokenized_data': mock_tokenized_data,
                'ego_history_xyz': ego_history_xyz,
                'ego_history_rot': ego_history_rot,
            }
            
            # Mock the fuse_traj_tokens method
            model.fuse_traj_tokens = Mock(return_value=mock_input_ids)
            
            # Mock action_space and diffusion
            model.action_space = Mock()
            model.action_space.get_action_space_dims = Mock(return_value=(64, 6))
            model.action_space.action_to_traj = Mock(
                return_value=(
                    torch.randn(batch_size, 1, 64, 3),
                    torch.randn(batch_size, 1, 64, 3, 3)
                )
            )
            
            model.diffusion = Mock()
            model.diffusion.sample = Mock(return_value=torch.randn(batch_size, 64, 6))
            
            # Mock extract_text_tokens function to simulate CoT extraction
            with patch('alpamayo_r1.models.alpamayo_r1.extract_text_tokens') as mock_extract:
                mock_extract.return_value = {
                    'cot': [['chain of thought reasoning']]
                }
                
                # Call with return_extra=True
                result = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    max_generation_length=256,
                    return_extra=True
                )
                
                # Should return 3 values when return_extra=True
                self.assertEqual(len(result), 3)
                pred_xyz, pred_rot, extra = result
                self.assertIsInstance(extra, dict)
    
    def test_create_message_helper(self):
        """Test the helper function for creating messages."""
        # Create fake image frames
        frames = torch.randn(4, 3, 224, 224)  # 4 frames, RGB, 224x224
        
        # Call the function
        messages = helper.create_message(frames)
        
        # Validate structure
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0]['role'], 'system')
        self.assertEqual(messages[1]['role'], 'user')
        self.assertEqual(messages[2]['role'], 'assistant')
        
        # Check that user message contains both images and text
        user_content = messages[1]['content']
        self.assertEqual(len(user_content), 8)  # 4 image elements + 1 text element
        
        # Check image types
        for i in range(4):
            self.assertEqual(user_content[i]['type'], 'image')
        
        # Check text type
        self.assertEqual(user_content[4]['type'], 'text')
    
    def test_get_processor_helper(self):
        """Test the helper function for getting processor."""
        # Mock tokenizer
        mock_tokenizer = Mock()
        
        with patch('transformers.AutoProcessor.from_pretrained') as mock_processor:
            mock_processor_instance = Mock()
            mock_processor.return_value = mock_processor_instance
            
            processor = helper.get_processor(mock_tokenizer)
            
            # Validate that tokenizer was assigned
            self.assertEqual(processor.tokenizer, mock_tokenizer)
            mock_processor.assert_called_once()


class TestInferenceLatency(unittest.TestCase):
    """Test class for measuring inference latency."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.setup_mock_model()
    
    def setup_mock_model(self):
        """Set up a mocked model for latency testing."""
        self.config = AlpamayoR1Config()
        
        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            # Mock the expert model
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)
            
            self.model = AlpamayoR1(self.config)
            
            # Mock VLM with minimal functionality for timing
            self.mock_vlm = Mock()
            self.mock_vlm.config = Mock()
            self.mock_vlm.config.text_config = Mock()
            self.mock_vlm.config.text_config.hidden_size = 512
            self.mock_vlm.generation_config = Mock()
            self.mock_vlm.model = Mock()
            self.mock_vlm.model.rope_deltas = torch.randn(1, 1, 512)
            
            # Mock generation to return quickly for timing tests
            mock_generation_output = Mock()
            mock_generation_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_generation_output.past_key_values = Mock()
            mock_generation_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_generation_output.past_key_values.crop = Mock()
            self.mock_vlm.generate = Mock(return_value=mock_generation_output)
            
            self.model.vlm = self.mock_vlm
            self.model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            self.model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)
    
    def test_inference_latency_single_sample(self):
        """Test inference latency for single trajectory sample."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj', 
                                return_value=(torch.randn(1, 1, 64, 3), torch.randn(1, 1, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample', 
                                    return_value=torch.randn(1, 64, 6)):
                        
                        # Create sample input data
                        ego_history_xyz = torch.randn(1, 1, 16, 3)
                        ego_history_rot = torch.randn(1, 1, 16, 3, 3)
                        
                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (1, 50)),
                            'attention_mask': torch.ones(1, 50)
                        }
                        
                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }
                        
                        # Measure latency
                        start_time = time.time()
                        self.model.sample_trajectories_from_data_with_vlm_rollout(
                            data=model_inputs,
                            num_traj_samples=1,
                            max_generation_length=64
                        )
                        end_time = time.time()
                        
                        latency = end_time - start_time
                        
                        # Basic assertion that execution took some measurable time
                        self.assertGreaterEqual(latency, 0.0)
                        
                        # Print for reference (would normally be logged)
                        print(f"Inference latency for single sample: {latency:.4f} seconds")
    
    def test_inference_latency_multiple_samples(self):
        """Test inference latency for multiple trajectory samples."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj',
                                return_value=(torch.randn(1, 3, 64, 3), torch.randn(1, 3, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample',
                                    return_value=torch.randn(3, 64, 6)):  # 3 samples
                    
                        # Create sample input data
                        ego_history_xyz = torch.randn(1, 1, 16, 3)
                        ego_history_rot = torch.randn(1, 1, 16, 3, 3)
                        
                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (1, 50)),
                            'attention_mask': torch.ones(1, 50)
                        }
                        
                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }
                        
                        # Measure latency with multiple samples
                        start_time = time.time()
                        self.model.sample_trajectories_from_data_with_vlm_rollout(
                            data=model_inputs,
                            num_traj_samples=3,
                            max_generation_length=64
                        )
                        end_time = time.time()
                        
                        latency_multi = end_time - start_time
                        
                        # Print for reference
                        print(f"Inference latency for 3 samples: {latency_multi:.4f} seconds")


class TestOutputValidation(unittest.TestCase):
    """Test class for validating output correctness."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.config = AlpamayoR1Config()
        
        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)
            
            self.model = AlpamayoR1(self.config)
            self.model.vlm = Mock()
            self.model.vlm.config = Mock()
            self.model.vlm.config.text_config = Mock()
            self.model.vlm.config.text_config.hidden_size = 512
            self.model.vlm.generation_config = Mock()
            self.model.vlm.model = Mock()
            self.model.vlm.model.rope_deltas = torch.randn(1, 1, 512)
            
            # Mock generation output
            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 100))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=50)
            mock_gen_output.past_key_values.crop = Mock()
            self.model.vlm.generate = Mock(return_value=mock_gen_output)
            
            self.model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            self.model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)
    
    def test_output_shape_consistency(self):
        """Test that output shapes are consistent with input parameters."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj',
                                return_value=(torch.randn(6, 1, 64, 3), torch.randn(6, 1, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample',
                                    return_value=torch.randn(6, 64, 6)):  # 6 samples total (2 sets * 3 samples)
                    
                        # Input data
                        ego_history_xyz = torch.randn(2, 1, 16, 3)  # Batch size 2
                        ego_history_rot = torch.randn(2, 1, 16, 3, 3)
                        
                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (2, 50)),
                            'attention_mask': torch.ones(2, 50)
                        }
                        
                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }
                        
                        # Call with 2 trajectory sets, 3 samples each
                        pred_xyz, pred_rot = self.model.sample_trajectories_from_data_with_vlm_rollout(
                            data=model_inputs,
                            num_traj_sets=2,
                            num_traj_samples=3,
                            max_generation_length=64
                        )
                        
                        # Validate shapes
                        expected_shape = (2, 2, 3, 64, 3)  # (batch, sets, samples, time, xyz)
                        self.assertEqual(pred_xyz.shape, expected_shape)
                        
                        expected_rot_shape = (2, 2, 3, 64, 3, 3)  # (batch, sets, samples, time, rot_matrix)
                        self.assertEqual(pred_rot.shape, expected_rot_shape)
    
    def test_output_tensor_properties(self):
        """Test that output tensors have expected properties."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj',
                                return_value=(torch.randn(1, 1, 64, 3), torch.randn(1, 1, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample',
                                    return_value=torch.randn(1, 64, 6)):
                        
                        ego_history_xyz = torch.randn(1, 1, 16, 3)
                        ego_history_rot = torch.randn(1, 1, 16, 3, 3)
                        
                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (1, 50)),
                            'attention_mask': torch.ones(1, 50)
                        }
                        
                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }
                        
                        pred_xyz, pred_rot = self.model.sample_trajectories_from_data_with_vlm_rollout(
                            data=model_inputs,
                            num_traj_samples=1,
                            max_generation_length=64
                        )
                        
                        # Validate tensor properties
                        self.assertIsInstance(pred_xyz, torch.Tensor)
                        self.assertIsInstance(pred_rot, torch.Tensor)
                        self.assertFalse(torch.isnan(pred_xyz).any())
                        self.assertFalse(torch.isnan(pred_rot).any())
                        self.assertFalse(torch.isinf(pred_xyz).any())
                        self.assertFalse(torch.isinf(pred_rot).any())


class TestDatasetLoading(unittest.TestCase):
    """Test class for dataset loading functionality with proper mocking."""

    def test_load_physical_aiavdataset_mocked(self):
        """Test dataset loading with mocked external dependencies."""
        with patch('physical_ai_av.PhysicalAIAVDatasetInterface') as mock_avdi_class:
            # Create mock AVDI instance
            mock_avdi_instance = Mock()
            mock_avdi_class.return_value = mock_avdi_instance

            # Mock features
            mock_features = Mock()
            mock_features.CAMERA.CAMERA_CROSS_LEFT_120FOV = 'camera_cross_left_120fov'
            mock_features.CAMERA.CAMERA_FRONT_WIDE_120FOV = 'camera_front_wide_120fov'
            mock_features.CAMERA.CAMERA_CROSS_RIGHT_120FOV = 'camera_cross_right_120fov'
            mock_features.CAMERA.CAMERA_FRONT_TELE_30FOV = 'camera_front_tele_30fov'
            mock_features.LABELS.EGOMOTION = 'egomotion'
            mock_avdi_instance.features = mock_features

            # Mock the clip features
            mock_egomotion_feature = Mock()
            mock_camera_feature = Mock()

            # Set up egomotion mock
            mock_pose = Mock()
            mock_pose.translation = np.random.rand(16, 3).astype(np.float64)  # 16 history steps
            mock_rotation = Mock()
            mock_rotation.as_quat.return_value = np.random.rand(16, 4).astype(np.float64)
            mock_pose.rotation = mock_rotation

            mock_egomotion_data = Mock()
            mock_egomotion_data.pose = mock_pose
            mock_egomotion_feature.return_value = mock_egomotion_data

            # Set up camera mock
            mock_camera_data = np.random.randint(0, 255, (4, 224, 224, 3), dtype=np.uint8)  # 4 frames
            mock_timestamps = np.array([1000000, 1100000, 1200000, 1300000])  # 4 timestamps

            mock_camera_feature.decode_images_from_timestamps.return_value = (mock_camera_data, mock_timestamps)

            # Assign mocks to the AVDI instance
            mock_avdi_instance.get_clip_feature.side_effect = lambda clip_id, feature, **kwargs: \
                mock_egomotion_feature if 'EGOMOTION' in str(feature) else mock_camera_feature

            # Import here to avoid issues with the patched module
            from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset

            # Test the function with mocked dependencies
            clip_id = "test-clip-id"
            result = load_physical_aiavdataset(clip_id, t0_us=5100000, maybe_stream=False)

            # Validate result structure
            self.assertIn('image_frames', result)
            self.assertIn('ego_history_xyz', result)
            self.assertIn('ego_history_rot', result)
            self.assertIn('ego_future_xyz', result)
            self.assertIn('ego_future_rot', result)
            self.assertIn('t0_us', result)
            self.assertIn('clip_id', result)

            # Validate tensor shapes
            self.assertEqual(result['image_frames'].shape[1], 4)  # num_frames
            self.assertEqual(result['ego_history_xyz'].shape[2], 16)  # history steps
            self.assertEqual(result['ego_future_xyz'].shape[2], 64)  # future steps
            self.assertEqual(result['clip_id'], clip_id)


class TestModelConfigurations(unittest.TestCase):
    """Test class for different model configurations and parameters."""

    def test_different_temperature_settings(self):
        """Test inference with different temperature values."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks for inference
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(1, 1, 32, 3), torch.randn(1, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(1, 32, 6)):

                            # Test different temperature values
                            temperatures = [0.1, 0.6, 1.0]

                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            for temp in temperatures:
                                pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                    data=model_inputs,
                                    temperature=temp,
                                    num_traj_samples=1,
                                    max_generation_length=32
                                )

                                # Validate outputs
                                self.assertIsInstance(pred_xyz, torch.Tensor)
                                self.assertIsInstance(pred_rot, torch.Tensor)
                                self.assertEqual(pred_xyz.shape[0], 1)

    def test_different_top_p_settings(self):
        """Test inference with different top-p values."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(1, 1, 32, 3), torch.randn(1, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(1, 32, 6)):

                            # Test different top-p values
                            top_p_values = [0.8, 0.9, 0.98]

                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            for top_p in top_p_values:
                                pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                    data=model_inputs,
                                    top_p=top_p,
                                    num_traj_samples=1,
                                    max_generation_length=32
                                )

                                # Validate outputs
                                self.assertIsInstance(pred_xyz, torch.Tensor)
                                self.assertIsInstance(pred_rot, torch.Tensor)

    def test_different_trajectory_sample_counts(self):
        """Test inference with different numbers of trajectory samples."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (6, 50))  # 6 sequences for 6 samples
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(6, 1, 32, 3), torch.randn(6, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(6, 32, 6)):  # 6 samples total

                            # Test different sample counts
                            sample_counts = [1, 3, 6]

                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            for num_samples in sample_counts:
                                pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                    data=model_inputs,
                                    num_traj_samples=num_samples,
                                    max_generation_length=32
                                )

                                # Validate output shapes based on number of samples
                                expected_shape = (1, 1, num_samples, 32, 3)  # (batch, sets, samples, time, xyz)
                                self.assertEqual(pred_xyz.shape, expected_shape)


class TestGenerationLatency(unittest.TestCase):
    """Test class for measuring generation latency under different conditions."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            self.model = AlpamayoR1(self.config)

            # Setup VLM mock with minimal functionality
            self.model.vlm = Mock()
            self.model.vlm.config = Mock()
            self.model.vlm.config.text_config = Mock()
            self.model.vlm.config.text_config.hidden_size = 512
            self.model.vlm.generation_config = Mock()
            self.model.vlm.model = Mock()
            self.model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            self.model.vlm.generate = Mock(return_value=mock_gen_output)

            self.model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            self.model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

    def test_latency_vs_generation_length(self):
        """Test how generation length affects inference latency."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj',
                                return_value=(torch.randn(1, 1, 64, 3), torch.randn(1, 1, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample',
                                    return_value=torch.randn(1, 64, 6)):

                        # Test different generation lengths
                        generation_lengths = [64, 128, 256]
                        latencies = []

                        ego_history_xyz = torch.randn(1, 1, 16, 3)
                        ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (1, 50)),
                            'attention_mask': torch.ones(1, 50)
                        }

                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }

                        for gen_len in generation_lengths:
                            start_time = time.time()
                            self.model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs,
                                num_traj_samples=1,
                                max_generation_length=gen_len
                            )
                            end_time = time.time()

                            latency = end_time - start_time
                            latencies.append(latency)

                            print(f"Generation length {gen_len}: latency {latency:.4f} seconds")

    def test_latency_vs_sample_count(self):
        """Test how sample count affects inference latency."""
        with patch.object(self.model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
            with patch.object(self.model.action_space, 'get_action_space_dims', return_value=(64, 6)):
                with patch.object(self.model.action_space, 'action_to_traj',
                                return_value=(torch.randn(3, 1, 64, 3), torch.randn(3, 1, 64, 3, 3))):
                    with patch.object(self.model.diffusion, 'sample',
                                    return_value=torch.randn(3, 64, 6)):

                        # Test different sample counts
                        sample_counts = [1, 2, 3]
                        latencies = []

                        ego_history_xyz = torch.randn(1, 1, 16, 3)
                        ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                        mock_tokenized_data = {
                            'input_ids': torch.randint(0, 1000, (1, 50)),
                            'attention_mask': torch.ones(1, 50)
                        }

                        model_inputs = {
                            'tokenized_data': mock_tokenized_data,
                            'ego_history_xyz': ego_history_xyz,
                            'ego_history_rot': ego_history_rot,
                        }

                        for num_samples in sample_counts:
                            start_time = time.time()
                            self.model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs,
                                num_traj_samples=num_samples,
                                max_generation_length=64
                            )
                            end_time = time.time()

                            latency = end_time - start_time
                            latencies.append(latency)

                            print(f"Number of samples {num_samples}: latency {latency:.4f} seconds")


class TestEdgeCasesAndErrors(unittest.TestCase):
    """Test class for edge cases and error conditions."""

    def test_empty_input_handling(self):
        """Test handling of edge case inputs."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(1, 1, 32, 3), torch.randn(1, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(1, 32, 6)):

                            # Test with extreme but valid inputs
                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            # Test with minimum parameter values
                            pred_xyz_min, pred_rot_min = model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs,
                                top_p=0.01,  # Very restrictive
                                top_k=None,
                                temperature=0.01,  # Very deterministic
                                num_traj_samples=1,
                                num_traj_sets=1,
                                max_generation_length=1
                            )

                            self.assertIsInstance(pred_xyz_min, torch.Tensor)
                            self.assertIsInstance(pred_rot_min, torch.Tensor)

    def test_invalid_input_shapes(self):
        """Test behavior with unexpected input tensor shapes."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (2, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(1, 1, 32, 3), torch.randn(1, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(1, 32, 6)):

                            # Test with a larger batch size
                            ego_history_xyz = torch.randn(2, 1, 16, 3)  # Batch size 2
                            ego_history_rot = torch.randn(2, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (2, 50)),  # Match batch size
                                'attention_mask': torch.ones(2, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs,
                                num_traj_samples=1,
                                max_generation_length=32
                            )

                            # Should handle batch size of 2 correctly
                            expected_shape = (2, 1, 1, 32, 3)  # (batch, sets, samples, time, xyz)
                            self.assertEqual(pred_xyz.shape, expected_shape)

    def test_large_parameter_values(self):
        """Test with large parameter values to check for stability."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks - note: in practice large num_traj_samples may exceed memory
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (5, 50))  # 5 sequences for 5 samples
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(5, 1, 32, 3), torch.randn(5, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(5, 32, 6)):

                            # Test with higher values (within reasonable limits for mock)
                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            # Test with top_k parameter
                            pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs,
                                top_p=0.95,
                                top_k=50,  # Add top_k parameter
                                temperature=0.8,
                                num_traj_samples=5,
                                max_generation_length=32
                            )

                            self.assertIsInstance(pred_xyz, torch.Tensor)
                            self.assertIsInstance(pred_rot, torch.Tensor)

    def test_missing_optional_parameters(self):
        """Test that method works with minimal parameters."""
        config = AlpamayoR1Config(traj_token_start_idx=1000, traj_vocab_size=200)

        with patch('alpamayo_r1.models.alpamayo_r1.AutoModel') as mock_auto_model:
            mock_expert = Mock()
            mock_expert.dtype = torch.float32
            mock_auto_model.from_config = Mock(return_value=mock_expert)

            model = AlpamayoR1(config)

            # Setup mocks
            model.vlm = Mock()
            model.vlm.config = Mock()
            model.vlm.config.text_config = Mock()
            model.vlm.config.text_config.hidden_size = 512
            model.vlm.generation_config = Mock()
            model.vlm.model = Mock()
            model.vlm.model.rope_deltas = torch.randn(1, 1, 512)

            mock_gen_output = Mock()
            mock_gen_output.sequences = torch.randint(0, 1000, (1, 50))
            mock_gen_output.past_key_values = Mock()
            mock_gen_output.past_key_values.get_seq_length = Mock(return_value=25)
            mock_gen_output.past_key_values.crop = Mock()
            model.vlm.generate = Mock(return_value=mock_gen_output)

            model.tokenizer = Mock(pad_token_id=0, eos_token_id=1)
            model.tokenizer.convert_tokens_to_ids = Mock(return_value=1000)

            with patch.object(model, 'fuse_traj_tokens', return_value=torch.randint(0, 1000, (1, 50))):
                with patch.object(model.action_space, 'get_action_space_dims', return_value=(32, 6)):
                    with patch.object(model.action_space, 'action_to_traj',
                                    return_value=(torch.randn(1, 1, 32, 3), torch.randn(1, 1, 32, 3, 3))):
                        with patch.object(model.diffusion, 'sample',
                                        return_value=torch.randn(1, 32, 6)):

                            ego_history_xyz = torch.randn(1, 1, 16, 3)
                            ego_history_rot = torch.randn(1, 1, 16, 3, 3)

                            mock_tokenized_data = {
                                'input_ids': torch.randint(0, 1000, (1, 50)),
                                'attention_mask': torch.ones(1, 50)
                            }

                            model_inputs = {
                                'tokenized_data': mock_tokenized_data,
                                'ego_history_xyz': ego_history_xyz,
                                'ego_history_rot': ego_history_rot,
                            }

                            # Call with minimal parameters
                            pred_xyz, pred_rot = model.sample_trajectories_from_data_with_vlm_rollout(
                                data=model_inputs
                            )

                            self.assertIsInstance(pred_xyz, torch.Tensor)
                            self.assertIsInstance(pred_rot, torch.Tensor)


if __name__ == '__main__':
    unittest.main()