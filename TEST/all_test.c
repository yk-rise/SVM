#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../Source/current.h"

#include "../Source/svm.h"

#define FRAME_CUT 2
#define NUM_FRAMES 12
#define POINTS_PER_FRAME 6


double means[16] = {1.0, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6, 0.8,
                   1.5, 0.7, 0.9, 1.1, 1.3, 1.4, 1.6, 1.8};
double std[16] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                  0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6};

/* 构造一个帧：部分点为有效，部分点为无效，确保有至少一个有效点 */
static void make_frame(Point *pts, int n, int frame_idx) {
    for (int i = 0; i < n; ++i) {
        /* 默认无效值 */
        pts[i].r = INVALID_VAL;
        pts[i].v = INVALID_VAL;
        pts[i].a = INVALID_VAL;
        pts[i].p = INVALID_VAL;
    }
    /* 设置若干有效点：保持在 VALID_R/VALID_V/VALID_A 范围内 */
    int base = frame_idx * 10;
    for (int i = 0; i < n; ++i) {
        /* 让第 (i%3) 个为有效，幅值递增，其他留作无效或超界 */
        if ((i % 3) == 0) {
            pts[i].r = VALID_R * 0.9;          /* 有效距离 */
            pts[i].v = VALID_V * 0.5;          /* 有效速度 */
            pts[i].a = 0.0;                    /* 有效角度 */
            pts[i].p = base + 10.0 + i * 1.0;  /* 幅值 */
        } else if ((i % 3) == 1) {
            /* 超出角度 -> 无效 */
            pts[i].r = VALID_R * 0.9;
            pts[i].v = VALID_V * 0.5;
            pts[i].a = VALID_A + 1.0; /* 超出角度 */
            pts[i].p = base + 100.0 + i;
        } else {
            /* 超出距离 -> 无效 */
            pts[i].r = VALID_R + 1.0;
            pts[i].v = VALID_V * 0.5;
            pts[i].a = 0.0;
            pts[i].p = base + 200.0 + i;
        }
    }
}

static void print_point(const Point *p) {
    if (!p) return;
    printf("Point(r=%.3g v=%.3g a=%.3g p=%.3g)\n", p->r, p->v, p->a, p->p);
}

static void print_features(double *f, int m) {
    printf("features:");
    for (int i = 0; i < m; ++i) printf(" %.6g", f[i]);
    printf("\n");
}

int main(void) {
    /* 初始化队列 */
    CircularQueue q;
    int r = queue_init(&q, DEFAULT_QUEUE_LEN);
    assert(r == 0);

    printf("FRAME_CUT=%d QUEUE capacity=%d VALID_R=%.2f VALID_V=%.2f VALID_A=%.2f\n\n", FRAME_CUT, q.capacity, VALID_R, VALID_V, VALID_A);

    /* 用于导出与计算 */
    TimeSeries ts, ts_out;
    ValidSegment seg;
    double features[FEATURE_DIM]; /* calc_feature 在实现中写入 16 个 feature */

    /* 按帧处理 */
    for (int f = 0; f < NUM_FRAMES; ++f) {
        Point frame[POINTS_PER_FRAME];
        make_frame(frame, POINTS_PER_FRAME, f);
        printf("Frame %2d full points:\n", f);
        for (int i = 0; i < POINTS_PER_FRAME; ++i) {
            printf("  [%2d] ", i);
            print_point(&frame[i]);
        }
        printf("--------------------------------\n");

        /* 对当前帧做聚合（选取有效范围内幅值最大的点） */
        Point agg;
        r = pointcloud_aggregate(frame, POINTS_PER_FRAME, &agg);
        if (r != 0) {
            printf("frame %d: pointcloud_aggregate returned %d (skip)\n", f, r);
            continue;
        }
        printf("frame %2d aggregated point: ", f);
        print_point(&agg);

        /* 更新队列 */
        r = queue_update(&q, &agg);
        if (r != 0) {
            printf("frame %d: queue_update returned %d\n", f, r);
            continue;
        }

        /* 每隔 FRAME_CUT 导出并处理一次 */
        if ((f + 1) % FRAME_CUT == 0) {
            memset(&ts, 0, sizeof(ts));
            r = queue_to_timeseries(&q, &ts);
            if (r != 0) {
                printf("frame %d: queue_to_timeseries returned %d\n", f, r);
                continue;
            }
            printf("=== After frame %d: exported TimeSeries (n=%d) ===\n", f, ts.n);
            /* 打印部分 p 值供观察 */
            printf("ts.p:");
            for (int i = 0; i < ts.n; ++i) {
                if (is_valid(ts.p[i])) printf(" %.3g", ts.p[i]);
                else printf(" X");
            }
            printf("\n");

            /* 提取有效段并清理（函数签名：extract_valid_segment(ts, &ts_out, &seg)） */
            memset(&ts_out, 0, sizeof(ts_out));
            r = extract_valid_segment(&ts, &ts_out, &seg);
            printf("extract_valid_segment returned %d\n", r);
            if (r == 0) {
                printf("selected segment: start=%d end=%d valid_points=%d\n",
                       seg.start_idx, seg.end_idx, seg.valid_points);
                printf("cleaned ts_out (n=%d) p:", ts_out.n);
                for (int i = 0; i < ts_out.n; ++i) printf(" %.3g", ts_out.p[i]);
                printf("\n");

                /* 计算特征 */
                r = calc_feature(&ts_out, features);
                if (r == 0) {
                    print_features(features, 16);
                } else {
                    printf("calc_feature returned %d\n", r);
                }
                /* 高斯归一化 */
                r = gaus_normalization(features, means, std); /* 此处传 NULL 测试异常处理 */
                if (r == 0) {
                    print_features(features, 16);
                } else {
                    printf("gaus_normalization returned %d\n", r);
                }
                /* 预测 */
                r = predict(features);
                printf("prediction: %d\n", r);
            } else {
                printf("no valid segment found in exported ts\n");
            }
            printf("=============================================\n");
        }
    }

    printf("full pipeline test completed\n");
    return 0;
}