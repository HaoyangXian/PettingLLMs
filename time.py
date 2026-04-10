import re
import pytimeparse
import matplotlib.pyplot as plt


def main():
    with open('./nohup_1.log', 'r') as f:
        lines = [line.strip() for line in f]
    
    rollout_pattern = r'Rollouts \(\d+/\d+\): 100%\|.*?\| \d+/\d+ \[(\d+:\d+)<'
    # Step 2:   2%|▏         | 3/200 [35:55<41:57:37, 766.79s/it]
    train_time_pattern = r'^Step \d+.*?\[(\d+:\d+(?::\d+)?)<'
    
    rollout_time_list = []
    train_time_list = []
    for line in lines:
        rollout_match = re.search(rollout_pattern, line)
        if rollout_match:
            rollout_time = rollout_match.group(1)
            rollout_time_list.append(pytimeparse.parse(rollout_time))
            continue
        
        train_match = re.search(train_time_pattern, line)
        if train_match:
            train_time = train_match.group(1)
            train_time_list.append(pytimeparse.parse(train_time))
        
    rollout_time_list = rollout_time_list[::2]
    train_time_list = train_time_list[::2]
    
    print(len(rollout_time_list), len(train_time_list))
    
    rollout_accumulated_time_list = [sum(rollout_time_list[:i]) for i in range(len(rollout_time_list) + 1)]
    print("Rollout times (seconds):", rollout_accumulated_time_list)
    print("Total rollout time (seconds):", train_time_list)

    fig, ax = plt.subplots()
    ax.plot(train_time_list, label='total_time')
    ax.plot(rollout_accumulated_time_list, label='rollout_time')
    ax.set_xlabel('Step')
    ax.set_ylabel('Seconds')
    ax.legend()
    plt.tight_layout()
    plt.savefig('time.png', dpi=600)
    # plt.show()
    plt.savefig('time.png')
    

if __name__ == '__main__':
    main()
