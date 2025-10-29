
def get_prompts(path):
    with open(path, 'r') as f:
        prompts = [line.strip() for line in f.readlines()]

    return parse_prompt(prompts)

def parse_prompt(prompts):
    # filename start with #
    filenames = []
    text_prompts = []
    for i, prompt in enumerate(prompts):
        if prompt.startswith('#'):
            parts = prompt.split(' ', 1)
            if parts[1] == 'Prompt' or parts[1] == 'prompt':
                continue
            filenames.append(parts[1])  # remove #
            prompt = prompts[i+1]    # next line is the actual prompt
            text_prompts.append(prompt)

    return filenames, text_prompts
if __name__ == "__main__":
    print(get_prompts("p2/audio-flamingo3/prompt.txt"))