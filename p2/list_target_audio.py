import os

def list_audio_files(dir, prefix='', postfix=''):
    audio_files = []
    for filename in sorted(os.listdir(dir)):
        if (filename.endswith(postfix + '.wav') or filename.endswith(postfix + '.mp3')) and filename.startswith(prefix):
            audio_files.append(os.path.join(dir, filename))
    
    return audio_files

if __name__ == "__main__":
    dir = "Deep_MIR_hw2/target_music_list_60s"
    audio_files = list_audio_files(dir)
    quoted_files = [f'"{f}"' for f in audio_files]
    output_string = (
        '[\n' 
        + ',\n'.join(quoted_files) 
        + '\n],'
    )
    
    print(output_string)