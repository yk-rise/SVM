#include <stdio.h>
#include <stdlib.h>

#define N_FEATURES 16
#define N_CLASSES 3
#define N_INTERCEPTS 3

// 引入预计算好的 W
#include "W.txt"
#include "config.h"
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
