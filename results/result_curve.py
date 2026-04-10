import matplotlib.pyplot as plt


def main():

    base_scores = [28.00, 29.33, 27.33, 27.33, 29.33, 30.67, 30.00, 28.00]
    filter_scores = [28.00, 26.00, 28.00, 23.33, 25.33, 26.67, 29.33, 30.00, 30.00, 31.33]

    # base_x = list(range(0, len(base_scores) * 10, 10))      # [0, 10, 20, 30, 40]
    base_x = [0, 5, 10, 15, 20, 25, 30, 40]
    # filter_x = list(range(0, len(filter_scores) * 10, 10))  # [0, 10, 20, 30, 40, 50]
    filter_x = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50]

    fig, ax = plt.subplots()
    ax.plot(base_x, base_scores, label='train_all', marker='o')
    ax.plot(filter_x, filter_scores, label='train_reasoner', marker='o')

    ax.set_xlabel('Step')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(range(0, 51, 10))  # 确保刻度显示 0~50
    ax.legend()
    plt.tight_layout()
    plt.savefig('result_curve.png', dpi=600)
    

if __name__ == '__main__':
    main()
