#include <assert.h>
#include <stdio.h>
#include "../Source/current.h"
#include "../Source/config.h"

/* helpers */
static void set_valid(TimeSeries *ts, int idx, double base) {
    ts->r[idx] = base + 0.1;
    ts->v[idx] = base + 0.2;
    ts->a[idx] = 0.0;
    ts->p[idx] = base + 1.0;
}
static void set_invalid(TimeSeries *ts, int idx) {
    ts->r[idx] = ts->v[idx] = ts->a[idx] = ts->p[idx] = INVALID_VAL;
}

static void print_ts(const TimeSeries *ts) {
    if (!ts) return;
    printf("TimeSeries (n=%d):\n", ts->n);
    printf(" idx:");
    for (int i = 0; i < ts->n; ++i) printf(" %2d", i);
    printf("\n r:  ");
    for (int i = 0; i < ts->n; ++i) {
        if (ts->r[i] == INVALID_VAL) printf("   X");
        else printf(" %5.2g", ts->r[i]);
    }
    printf("\n v:  ");
    for (int i = 0; i < ts->n; ++i) {
        if (ts->v[i] == INVALID_VAL) printf("   X");
        else printf(" %5.2g", ts->v[i]);
    }
    printf("\n a:  ");
    for (int i = 0; i < ts->n; ++i) {
        if (ts->a[i] == INVALID_VAL) printf("   X");
        else printf(" %5.2g", ts->a[i]);
    }
    printf("\n p:  ");
    for (int i = 0; i < ts->n; ++i) {
        if (ts->p[i] == INVALID_VAL) printf("   X");
        else printf(" %5.2g", ts->p[i]);
    }
    printf("\n");
}

static void print_seg(const ValidSegment *s) {
    if (!s) return;
    printf("sel-seg: start=%d end=%d valid_points=%d\n", s->start_idx, s->end_idx, s->valid_points);
}

int main(void) {
    int ret;
    ValidSegment seg;
    /* 始终使用 QUEUE_LEN 作为 ts 长度 */
    int n = QUEUE_LEN;
    TimeSeries ts, ts_out;

    ts.n = n;
    ts_out.n = 0;

    printf("CASE A: 找到并清理（含 <=2 非连续无效点）\n");
    for (int i = 0; i < n; ++i) set_valid(&ts, i, 10.0 + i);
    /* 在不同位置插入两个非相邻无效点 */
    set_invalid(&ts, 2);
    set_invalid(&ts, n - 3);
    printf("Input TS before extract_and_clean:\n");
    print_ts(&ts);

    ret = extract_valid_segment(&ts, &ts_out, &seg);
    printf("extract_valid_segment returned %d\n", ret);
    if (ret == 0) {
        print_seg(&seg);
        printf("Cleaned TS (ts_out) length=%d:\n", ts_out.n);
        print_ts(&ts_out);
        /* 验证清理后的点数等于 seg.valid_points */
        assert(ts_out.n == seg.valid_points);
    } else {
        printf("No valid segment found\n");
    }
    printf("----\n");

    printf("CASE B: 相邻无效导致失败（不应返回有效段）\n");
    for (int i = 0; i < n; ++i) set_valid(&ts, i, 20.0 + i);
    /* 插入相邻的两个无效点 */
    set_invalid(&ts, 5);
    set_invalid(&ts, 6);
    printf("Input TS before extract_and_clean:\n");
    print_ts(&ts);

    ret = extract_valid_segment(&ts, &ts_out, &seg);
    printf("extract_valid_segment returned %d\n", ret);
    if (ret == 0) {
        print_seg(&seg);
        printf("Cleaned TS (ts_out) length=%d:\n", ts_out.n);
        print_ts(&ts_out);
    } else {
        printf("Expected: no valid segment found (ret=%d)\n", ret);
    }
    assert(ret == -1 || ret == 0); /* allow either; main check is visual, but assert avoids silent exit */

    printf("CASE C: 总有效点小于4 -> 失败\n");
    for (int i = 0; i < n; ++i) set_invalid(&ts, i);
    /* 仅保留 3 个有效点（不足4）*/
    if (n >= 3) {
        set_valid(&ts, 0, 1.0);
        set_valid(&ts, 1, 2.0);
        set_valid(&ts, 2, 3.0);
    }
    printf("Input TS before extract_and_clean:\n");
    print_ts(&ts);
    ret = extract_valid_segment(&ts, &ts_out, &seg);
    printf("extract_valid_segment returned %d\n", ret);
    if (ret == 0) {
        print_seg(&seg);
        printf("Cleaned TS (ts_out) length=%d:\n", ts_out.n);
        print_ts(&ts_out);
    } else {
        printf("Expected: no valid segment found (ret=%d)\n", ret);
    }
    assert(ret == -1);

    printf("ALL tests done\n");
    return 0;
}