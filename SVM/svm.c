#include <stdio.h>
#include <stdlib.h>

#define N_FEATURES 16
#define N_CLASSES 3
#define N_INTERCEPTS 3

// 引入预计算好的 W
#include "W.txt"

// 对应每个二分类器的偏置
double intercepts[N_INTERCEPTS] = {-0.13640797240170177, 0.09144815021322855, 0.033269591280286906};

// One-vs-One 多分类预测
int predict(double features[]) {
    double decisions[N_INTERCEPTS];
    for (int d = 0; d < N_INTERCEPTS; d++) {
        decisions[d] = 0.0;
        for (int f = 0; f < N_FEATURES; f++)
            decisions[d] += W[d][f] * features[f];
        decisions[d] += intercepts[d];
    }

    // 投票法
    int votes[N_CLASSES] = {0};
    int d = 0;
    for (int i = 0; i < N_CLASSES; i++) {
        for (int j = i + 1; j < N_CLASSES; j++) {
            votes[decisions[d] > 0 ? i : j]++;
            d++;
        }
    }

    int max_votes = -1;
    int classIdx = -1;
    for (int i = 0; i < N_CLASSES; i++) {
        if (votes[i] > max_votes) {
            max_votes = votes[i];
            classIdx = i;
        }
    }
    return classIdx;
}

// 测试主函数
int main(int argc, const char *argv[]) {
    if (argc < 2) {
        printf("Usage: %s test_data.csv\n", argv[0]);
        return 1;
    }

    const char *filename = argv[1];
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        printf("Failed to open file: %s\n", filename);
        return 1;
    }

    int correct = 0;
    int total = 0;
    int confusion[N_CLASSES][N_CLASSES] = {0}; // [真实][预测]

    char line[1024];
    while (fgets(line, sizeof(line), fp)) {
        double features[N_FEATURES];
        int true_label;

        char *ptr = line;
        for (int i = 0; i < N_FEATURES; i++) {
            features[i] = strtod(ptr, &ptr);
            if (*ptr == ',') ptr++;
        }
        true_label = (int)strtol(ptr, NULL, 10);

        int pred = predict(features);

        if (pred == true_label) correct++;
        total++;

        if (true_label >= 0 && true_label < N_CLASSES && pred >=0 && pred < N_CLASSES)
            confusion[true_label][pred]++;
    }

    fclose(fp);

    // 输出准确率
    double accuracy = (double)correct / total;
    printf("Accuracy: %.4f (%d/%d)\n", accuracy, correct, total);

    // 输出混淆矩阵
    printf("Confusion Matrix:\n");
    for (int i = 0; i < N_CLASSES; i++) {
        for (int j = 0; j < N_CLASSES; j++) {
            printf("%d ", confusion[i][j]);
        }
        printf("\n");
    }

    return 0;
}