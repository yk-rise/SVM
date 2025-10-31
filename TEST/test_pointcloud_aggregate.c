#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include "../Source/current.h"
#include "../Source/config.h"

void test_pointcloud_aggregate() {
    Point points_basic[3] = {{0.1, 0.0, 0.0, 1.0}, {0.2, 0.0, 0.0, 2.0}, {3.0, 0.0, 0.0, 3.0}};
    Point aggregate;

    // 基本边界检查
    assert(pointcloud_aggregate(NULL, 3, &aggregate) == -1);
    assert(pointcloud_aggregate(points_basic, 0, &aggregate) == -1);
    assert(pointcloud_aggregate(points_basic, 3, NULL) == -1);

    // 正常情况（只含有效点）
    assert(pointcloud_aggregate(points_basic, 3, &aggregate) == 0);
    assert(aggregate.p == 2.0);

    // 添加超出有效范围的点，以及有效范围内的点
    Point points_mixed[6] = {
        /* 超出角度范围（a > VALID_A）——应被忽略，即使幅值很大 */
        {1.0, 0.0, VALID_A + 1.0, 100.0},
        /* 超出距离范围（r > VALID_R）——应被忽略 */
        {VALID_R + 1.0, 0.0, 0.0, 200.0},
        /* 超出速度范围（v > VALID_V）——应被忽略 */
        {1.0, VALID_V + 1.0, 0.0, 300.0},
        /* 有效点（幅值中等）*/
        {0.3, 0.0, 0.0, 50.0},
        /* 有效点（幅值最大）*/
        {1.0, 0.0, 0.0, 400.0},
        /* 无效点（负角度在范围内，但距离在范围外）*/
        {4.0, 0.0, -VALID_A + 0.1, 150.0}
    };

    // 期望选中幅值为400且在有效范围内的点（第五个元素）
    int ret = pointcloud_aggregate(points_mixed, 6, &aggregate);
    assert(ret == 0);
    assert(aggregate.p == 400.0);
    assert(aggregate.r == 1.0);
    assert(aggregate.a == 0.0);

    printf("test_pointcloud_aggregate: mixed-range test passed\n");
}

int main(void) {
    printf("start test_pointcloud_aggregate...\n");
    test_pointcloud_aggregate();
    printf("ALL tests passed\n");
    return 0;
}