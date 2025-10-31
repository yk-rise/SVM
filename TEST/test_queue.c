#include <assert.h>
#include <stdio.h>
#include "../Source/current.h"

static void print_queue(const CircularQueue *q) {
    if (!q) return;
    printf("queue (len=%d, cap=%d, head=%d, tail=%d):", q->len, q->capacity, q->head, q->tail);
    for (int i = 0; i < q->len; i++) {
        int idx = (q->head + i) % q->capacity;
        printf(" %g", q->buf[idx].p);
    }
    printf("\n");
}

static void print_timeseries(const TimeSeries *ts, int len) {
    if (!ts || len <= 0) return;
    printf("TimeSeries (len=%d):\n", len);
    printf(" r:");
    for (int i = 0; i < len; i++) printf(" %g", ts->r[i]);
    printf("\n v:");
    for (int i = 0; i < len; i++) printf(" %g", ts->v[i]);
    printf("\n a:");
    for (int i = 0; i < len; i++) printf(" %g", ts->a[i]);
    printf("\n p:");
    for (int i = 0; i < len; i++) printf(" %g", ts->p[i]);
    printf("\n");
}

int main(void) {
    int r;
    CircularQueue q;
    Point p1 = {1.0, 2.0, 3.0, 4.0};
    Point p2 = {5.0, 6.0, 7.0, 8.0};

    // queue_init: NULL 检查
    r = queue_init(NULL, 0);
    assert(r == -1);

    // queue_init: 无效容量 -> 使用 DEFAULT_QUEUE_LEN
    r = queue_init(&q, -5);
    assert(r == 0);
    assert(q.capacity == DEFAULT_QUEUE_LEN);
    assert(q.head == 0 && q.tail == 0 && q.len == 0);

    // queue_update: 空指针检查
    r = queue_update(NULL, &p1);
    assert(r == -1);
    r = queue_update(&q, NULL);
    assert(r == -1);

    // queue_update: 正常插入
    r = queue_update(&q, &p1);
    assert(r == 0);
    assert(q.len == 1);
    int idx_last = (q.tail + q.capacity - 1) % q.capacity;
    assert(q.buf[idx_last].p == p1.p);
    printf("After first insert:\n");
    print_queue(&q);
    printf("---------------------------------------\n");

    // 再插入一个
    r = queue_update(&q, &p2);
    assert(r == 0);
    assert(q.len == 2);
    printf("After second insert:\n");
    print_queue(&q);
    printf("---------------------------------------\n");

    // queue_to_timeseries: 导出检查
    TimeSeries ts;
    r = queue_to_timeseries(&q, &ts);
    assert(r == 0);
    // ts 的索引0 对应最老帧（q.head）
    assert(ts.p[0] == q.buf[q.head].p);
    print_timeseries(&ts, q.capacity); 
    printf("---------------------------------------\n");

    // 重新初始化队列为已知状态（清空）
    r = queue_init(&q, q.capacity);
    assert(r == 0);

    // 填满队列
    for (int i = 0; i < q.capacity; i++) {
        Point pt = {0.0, 0.0, 0.0, 100.0 + i}; // p = 100,101,...
        r = queue_update(&q, &pt);
        assert(r == 0);
    }
    assert(q.len == q.capacity);

    printf("Before overwrite:\n");
    print_queue(&q);
    printf("---------------------------------------\n");

    int old_head = q.head;
    // 再插入一个元素，触发覆盖最老元素（head 后移）
    Point extra = {0.0, 0.0, 0.0, 999.0};
    r = queue_update(&q, &extra);
    assert(r == 0);

    // 队列长度应仍为 capacity，head 前移1
    assert(q.len == q.capacity);
    assert(q.head == (old_head + 1) % q.capacity);

    // 最新插入的元素应位于 tail 的前一个位置
    int last_idx = (q.tail + q.capacity - 1) % q.capacity;
    assert(q.buf[last_idx].p == 999.0);

    printf("After overwrite:\n");
    print_queue(&q);
    printf("---------------------------------------\n");
    printf("tests passed\n");
    return 0;
}