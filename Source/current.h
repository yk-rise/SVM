#include <stdio.h>
#include <stdlib.h>
#include "config.h"
#include "math.h"
// 点云数据结构定义
typedef struct {
    double r;   /* 距离 */
    double v;   /* 速度 */
    double a;   /* 角度/方位 */
    double p;   /* 幅值 */
} Point;

// 循环队列结构定义
typedef struct {
    Point buf[QUEUE_LEN];
    int head;       /* 指向最老元素 */
    int tail;       /* 指向下一个写入位置（即最新元素的之后） */
    int len;        /* 当前有效元素数 */
    int capacity;   /* 窗长（队列长度） */
} CircularQueue;

// 时间序列
/* 输出的时间序列：用于保存若干帧的 R/V/A/P 序列 */
typedef struct {
    double r[QUEUE_LEN];
    double v[QUEUE_LEN];
    double a[QUEUE_LEN];
    double p[QUEUE_LEN];
    int n; // 时间序列点数
    
} TimeSeries;

// 有效时间序列
typedef struct {
    int start_idx;
    int end_idx; /* inclusive */
    int valid_points; /* 有效点数量 */
} ValidSegment;

int pointcloud_aggregate(const Point* points, int num_points, Point* aggregate);

int queue_update(CircularQueue* q, const Point* p);
int queue_init(CircularQueue *q, int capacity);
int queue_to_timeseries(const CircularQueue *q, TimeSeries *ts);

int extract_valid_segment(const TimeSeries *ts, TimeSeries *ts_out, ValidSegment *seg_out);
int is_valid(double x);
int calc_feature(const TimeSeries *ts, double* feature);
int gaus_normalization(double* feature, double* u, double* sigma);
