
#include "current.h"

int is_valid(double x) {
    return (x != INVALID_VAL);
}

int pointcloud_aggregate(const Point* points, int num_points, Point* aggregate){
    // 合法性检查
    if (points == NULL || num_points <= 0 || aggregate == NULL) {
        return -1;
    }
    int index = 0;
    double max = 0.0;
    for (int i = 0; i < num_points; i++) {
        // 有效范围内且幅值最大的点
        if (points[i].p > max && points[i].a <= VALID_A && points[i].a >= -VALID_A && points[i].r <= VALID_R && points[i].v <= VALID_V) {
            max = points[i].p;
            index = i;
        }
    }
    *aggregate = points[index];
    return 0;
}


int queue_update(CircularQueue* q, const Point* p){
    // 合法性检查
    if (q == NULL || p == NULL) {
        return -1;
    }
    // 窗口长度检查，如果窗口长度小于等于0或者大于队列长度，则调整窗口长度
    if (q->capacity <= 0 || q->capacity > QUEUE_LEN) {
        q->capacity = DEFAULT_QUEUE_LEN;
        /* 强制调整 head/tail/len */
        q->head = 0; q->tail = 0; q->len = 0;
        return -1;
    }
    // 更新队列
    q->buf[q->tail] = *p;
    q->tail = (q->tail + 1) % q->capacity;
    if (q->len < q->capacity) {
        q->len++;
    } else {
        /* 覆盖最老的元素 -> head 后移 */
        q->head = (q->head + 1) % q->capacity;
    }

    return 0;
}

/* 初始化队列 */
int queue_init(CircularQueue *q, int capacity) {
    if (!q){
        return -1;
    }
    // 窗口长度检查，如果窗口长度小于等于0或者大于队列长度，则调整窗口长度
    if (capacity <= 0 || capacity > QUEUE_LEN){
        capacity = DEFAULT_QUEUE_LEN;
    }
    q->head = 0; q->tail = 0; q->len = 0; q->capacity = capacity;
    // 初始化队列元素 为无效值
    for (int i=0;i<capacity;i++){
        q->buf[i].r = q->buf[i].v = q->buf[i].a = q->buf[i].p = INVALID_VAL;
    }

    return 0;
}


/* 从队列导出 TimeSeries（按时间升序：索引0为最老帧） */
int queue_to_timeseries(const CircularQueue *q, TimeSeries *ts) {
    if (!q || !ts){
        return -1;
    }

    for (int i=0;i<q->capacity;i++) {
        int idx = (q->head + i) % q->capacity;
        ts->r[i] = q->buf[idx].r;
        ts->v[i] = q->buf[idx].v;
        ts->a[i] = q->buf[idx].a;
        ts->p[i] = q->buf[idx].p;
    }
    ts->n = q->capacity;
    return 0;
}

int extract_valid_segment(const TimeSeries *ts, TimeSeries *ts_out, ValidSegment *seg_out) {
    if (!ts || !ts_out || !seg_out) return -1;
    int n = ts->n;
    if (n <= 0) return -1;

    for (int length = n; length >= VALID_NUM; --length) {
        for (int start = 0; start + length - 1 < n; ++start) {
            int end = start + length - 1;
            int valid_cnt = 0;
            int invalid_cnt = 0;
            int prev_invalid = 0;
            int adjacent_invalid_found = 0;

            // 扫描[start, end]
            for (int i = start; i <= end; ++i) {
                if (is_valid(ts->r[i]) && is_valid(ts->v[i]) &&
                    is_valid(ts->a[i]) && is_valid(ts->p[i])) {
                    valid_cnt++;
                    prev_invalid = 0;
                } else {
                    invalid_cnt++;
                    if (prev_invalid) adjacent_invalid_found = 1;
                    prev_invalid = 1;
                }
            }

            // 条件：最多两个非连续无效点
            if (valid_cnt >= 4 && invalid_cnt <= 2 && !adjacent_invalid_found) {
                seg_out->start_idx = start;
                seg_out->end_idx = end;
                seg_out->valid_points = valid_cnt;

                // ---------- 清理无效点并前移 ----------
                int out_idx = 0;
                for (int i = start; i <= end; ++i) {
                    if (is_valid(ts->r[i]) && is_valid(ts->v[i]) &&
                        is_valid(ts->a[i]) && is_valid(ts->p[i])) {
                        ts_out->r[out_idx] = ts->r[i];
                        ts_out->v[out_idx] = ts->v[i];
                        ts_out->a[out_idx] = ts->a[i];
                        ts_out->p[out_idx] = ts->p[i];
                        out_idx++;
                    }
                }
                ts_out->n = out_idx;
                return 0;
            }
        }
    }
    return -1;
}


// 比较函数
int cmp_double(const void *a, const void *b) {
    double diff = *(double*)a - *(double*)b;
    if (diff < 0) return -1;
    else if (diff > 0) return 1;
    else return 0;
}

// ==================== 中位数 ====================
double median_value(const double *arr, int n) {
    if (n <= 0) return 0.0;
    if (n == 1) return arr[0];

    // 拷贝数组，改变原数组数据
    double temp[n];
    for (int i = 0; i < n; i++)  temp[i] = arr[i];

    // 快速排序
    qsort(temp, n, sizeof(double), cmp_double);

    // 判断数组长度的奇偶
    double median;
    if (n % 2 == 0)
        median = (temp[n / 2 - 1] + temp[n / 2]) / 2.0;
    else
        median = temp[n / 2];

    // 返回中位数
    return median;
}

// ==================== 标准差 ====================
double std_value(const double *arr, int n) {
    if (n <= 1) return 0.0;

    double sum = 0.0,mean = 0.0, sum_sq = 0.0;

    // 求平均值
    for (int i = 0; i < n; i++)
        sum += arr[i];
    mean = sum/n;

    // 求差的平方和
    for (int i = 0; i < n; i++)
        sum_sq += pow(arr[i] - mean, 2);

    // 返回标准差
    return sqrt(sum_sq / n);  
}

// ==================== 斜率 ====================
double slope_feature(const double *arr, int n) {
    if (n <= 1) return 0.0;


    double max_v = arr[0], min_v = arr[0];
    int max_i = 0,min_i = 0;
    
    // 遍历获得最大值和最小值
    for (int i = 1; i < n; i++) {
        if (arr[i] > max_v)
        {
             max_v = arr[i];
             max_i = i;
        }
           
        if (arr[i] < min_v)
        {
            min_v = arr[i];
            min_i = i;
        }
    }

    // 判断除数是否为零
    if (max_i == min_i)  return 0.0;

    // 返回斜率
    return (max_v - min_v) / (max_i - min_i);
}

// ==================== 极差 ====================
double range_value(const double *arr, int n) {
    if (n <= 1) return 0.0;

    double max_v = arr[0], min_v = arr[0];
    
    // 遍历获得最大值和最小值
    for (int i = 1; i < n; i++) {
        if (arr[i] > max_v) max_v = arr[i];
        if (arr[i] < min_v) min_v = arr[i];
    }

    // 返回极差
    return max_v - min_v;
}

int calc_feature(const TimeSeries *ts, double* feature) {
    if (!ts || !feature) return -1;

    feature[0] = median_value(ts->r, ts->n);
    feature[1] = median_value(ts->v, ts->n);
    feature[2] = median_value(ts->a, ts->n);
    feature[3] = median_value(ts->p, ts->n);
    feature[4] = std_value(ts->r, ts->n);
    feature[5] = std_value(ts->v, ts->n);
    feature[6] = std_value(ts->a, ts->n);
    feature[7] = std_value(ts->p, ts->n);
    feature[8] = slope_feature(ts->r, ts->n);
    feature[9] = slope_feature(ts->v, ts->n);
    feature[10] = slope_feature(ts->a, ts->n);
    feature[11] = slope_feature(ts->p, ts->n);
    feature[12] = range_value(ts->r, ts->n);
    feature[13] = range_value(ts->v, ts->n);
    feature[14] = range_value(ts->a, ts->n);
    feature[15] = range_value(ts->p, ts->n);

    return 0;
}

int gaus_normalization(double* feature, double* u, double* sigma){
    if (!feature || !u || !sigma || *sigma == 0.0) return -1;

    for (int i = 0; i < FEATURE_DIM; i++) {
        feature[i] = (feature[i] - u[i]) / sigma[i];
    }

    return 0;
}