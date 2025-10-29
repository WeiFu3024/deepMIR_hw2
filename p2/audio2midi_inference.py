import os
from basic_pitch.inference import predict_and_save
from basic_pitch import ICASSP_2022_MODEL_PATH
from p2.list_target_audio import list_audio_files


# cuda_root = "/home/WillFu/micromamba/envs/coco/lib/python3.11/site-packages/triton/third_party/cuda"
# os.environ["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={cuda_root}" 

# ... rest of the code

def inference_basic_pitch(target_dir, output_dir, device='cuda'):
    # predict_and_save(
    #     <input-audio-path-list>,
    #     <output-directory>,
    #     <save-midi>,
    #     <sonify-midi>,
    #     <save-model-outputs>,
    #     <save-notes>,
    #     <model-path>
    # )
    # if device.startswith("cuda"):
    #     gpu_id = device.split(':')[-1]
    #     original_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    #     os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        
        # import tensorflow as tf
        # gpus = tf.config.experimental.list_physical_devices('GPU')
        # print(gpus)

    os.makedirs(output_dir, exist_ok=True)
    predict_and_save(
        list_audio_files(target_dir),
        output_dir,
        save_midi=True,
        sonify_midi=False,
        save_model_outputs=False,
        save_notes=False,
        model_or_model_path=ICASSP_2022_MODEL_PATH,
    )
    
    # if original_cuda_visible_devices is not None:
    #     os.environ['CUDA_VISIBLE_DEVICES'] = original_cuda_visible_devices
    # else:
    #     del os.environ['CUDA_VISIBLE_DEVICES']


if __name__ == "__main__":
    target_dir = "Deep_MIR_hw2/target_music_list_60s"
    output_dir = "p2/basic_pitch_outputs"
    device = "cuda:1"

    inference_basic_pitch(target_dir, output_dir, device=device)