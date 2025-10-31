import warnings
warnings.filterwarnings('ignore')
import os
import pandas as pd
import numpy as np
np.set_printoptions(threshold=np.inf, linewidth=np.inf)
from sklearn import svm
from sklearn.metrics import accuracy_score, confusion_matrix
from joblib import dump, load
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import time
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_iris
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn_porter import Porter
# 降维维度
PCA_DIM = 9

# 定义参数网格
param_grid = {
    'kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
    'C': [0.1, 1, 10],
    'gamma': [0.001, 0.01, 0.1],
    'degree': [2, 3, 4]
}
def read_all_csv(folder_path):
    """
    读取文件夹中所有CSV，存入字典
    key: 文件名（不含扩展名）
    value: numpy数组
    """
    data_dict = {}
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            key = os.path.splitext(file)[0]
            data = pd.read_csv(os.path.join(folder_path, file), header=None).values
            data_dict[key] = data.squeeze()  # 自动处理labels为1维
    return data_dict


def normalize_rowwise(arr):
    """
    对二维数组的每一行单独归一化到 [0, 1000]
    忽略 -9999，若整行全为 -9999 则保持原样
    """
    arr = arr.copy().astype(float)
    for i in range(arr.shape[0]):
        row = arr[i, :]
        valid_mask = row != -9999
        if np.any(valid_mask):
            valid_vals = row[valid_mask]
            min_val, max_val = valid_vals.min(), valid_vals.max()
            if min_val != max_val:
                arr[i, valid_mask] = (valid_vals - min_val) / (max_val - min_val) * 1000
            else:
                arr[i, valid_mask] = 500  # 若整行相等，归一为中间值

    return arr


def normalize_data_dict(data_dict):
    """
    对除labels外的每个key进行逐行归一化
    """
    norm_dict = {}
    for k, v in data_dict.items():
        if k == "labels":
            norm_dict[k] = v
        else:
            norm_dict[k] = normalize_rowwise(v)
    return norm_dict


def combine_features_and_labels(data_dict):
    """
    组合不同csv中的对应列数据形成特征向量，并重复对应labels
    """
    label = data_dict["labels"]
    keys = [k for k in data_dict.keys() if k != "labels"]

    # 确定矩阵形状
    num, ori_feature_num = data_dict[keys[0]].shape
    features, labels = [], []

    for j in range(ori_feature_num):
        for i in range(num):
            feature_vec = [data_dict[k][i, j] for k in keys]
            # 滤除无效数据
            if not any((val == -9999) or np.isnan(val) for val in feature_vec):
                features.append(feature_vec)
                labels.append(label[j])


    return np.array(features), np.array(labels)


def load_and_process(folder_path):
    """
    主流程函数
    """
    data_dict = read_all_csv(folder_path)
    norm_dict = normalize_data_dict(data_dict)
    features, labels = combine_features_and_labels(norm_dict)
    return features, labels, norm_dict


def get_valid_filename_4csv():
    """获取有效的文件名"""
    data_dir = '../Gesture_Data/Feature_Data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    while True:
        filename = input("请输入要读取的文件夹：")
        full_path = os.path.join(data_dir, filename )
        # 确保目录存在
        dirname = os.path.dirname(full_path)
        if dirname and not os.path.exists(dirname):
            try:
                os.makedirs(dirname)
            except Exception as e:
                print(f"创建目录失败：{e}")
                continue

        return full_path# 绘图设置

def plot_confusion_matrix(predictions, true_labels):
    """
    绘制混淆矩阵
    """
    # 计算混淆矩阵
    cm = confusion_matrix(true_labels, predictions)
    
    # 创建图形
    plt.figure(figsize=(10, 8))
    
    # 使用seaborn绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=sorted(np.unique(true_labels)),
                yticklabels=sorted(np.unique(true_labels)))
    
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.show()
    
    return cm

    
def compare_predictions(predictions, true_labels):
    """
    比较预测结果和真实标签，打印不同之处的详细信息
    """
    differences = []
    for i, (pred, true) in enumerate(zip(predictions, true_labels)):
        if pred != true:
            differences.append({
                'index': i,
                'predicted': pred,
                'true_label': true
            })
    
    if differences:
        print("\n预测错误的样本详情：")
        print("-" * 50)
        for diff in differences:
            print(f"序号: {diff['index']}")
            print(f"预测值: {diff['predicted']}")
            print(f"真实值: {diff['true_label']}")
            print("-" * 50)
        print(f"\n总错误数: {len(differences)}")
    else:
        print("\n所有预测都正确！")
    
    return differences

def apply_pca_by_labels(features, labels, n_components=5):
    """
    按labels分组对features进行PCA降维
    """
    # 获取所有唯一的标签
    unique_labels = np.unique(labels)
    
    # 存储每个类别的降维结果
    reduced_features = []
    reduced_labels = []
    
    # 对每个类别单独进行PCA
    for label in unique_labels:
        # 获取当前类别的特征
        class_features = features[labels == label]
        
        # 如果当前类别的样本数足够进行PCA
        if len(class_features) > 1:
            # 创建PCA对象
            pca = PCA(n_components=n_components)
            
            # 对当前类别进行降维
            reduced = pca.fit_transform(class_features)
            
            # 存储结果
            reduced_features.extend(reduced)
            reduced_labels.extend([label] * len(reduced))
            
            print(f"标签 {label} 的原始特征维度: {class_features.shape[1]}")
            print(f"标签 {label} 的PCA解释方差比: {pca.explained_variance_ratio_}")
            print(f"标签 {label} 的累计解释方差: {np.sum(pca.explained_variance_ratio_)}")
    
    return np.array(reduced_features), np.array(reduced_labels)

def plot_pca_results(features, labels):
    """
    绘制PCA降维后的结果散点图
    """
    plt.figure(figsize=(10, 8))
    
    # 获取所有唯一的标签
    unique_labels = np.unique(labels)
    
    # 为每个类别绘制散点图
    for label in unique_labels:
        # 获取当前类别的点
        mask = labels == label
        plt.scatter(features[mask, 0], features[mask, 1], label=f'Class {label}')
    
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title('PCA Results by Class')
    plt.legend()
    plt.grid(True)
    plt.show()

def save_to_csv(filename, data, labels):
            with open(filename, 'w') as f:
                for i in range(data.shape[0]):
                    line = ','.join([str(x) for x in data[i]]) + ',' + str(labels[i])
                    f.write(line + '\n')

if __name__ == "__main__":
    
    USE_MONI = True  # 是否使用模拟数据进行测试
    GRID_SEARCH = False  # 是否进行网格搜索优化参数
    #训练
    clf = svm.SVC(kernel='linear', C=1.0, gamma=0.1, degree=2,probability=True)
    
    if USE_MONI:
        # 生成数据
        n_samples = 10000  # 训练数据样本数量
        n_features = 16   # 特征数量
        n_classes = 3     # 类别数
        n_informative = 5  # 有信息的特征数量
        # 生成数据集
        X, y = datasets.make_classification(n_samples=n_samples, n_features=n_features,n_informative=n_informative, 
                                            n_classes=n_classes, random_state=42)
        
        # X, y = datasets.make_classification(n_samples=n_samples, n_features=n_features,n_informative=n_informative, 
        #                                     n_classes=n_classes, random_state=41)
        # X, y = datasets.make_classification(n_samples=n_samples, n_features=n_features,n_informative=n_informative, 
        #                                     n_classes=n_classes, random_state=40)
        # X, y = datasets.make_classification(n_samples=n_samples, n_features=n_features,n_informative=n_informative, 
        #                                     n_classes=n_classes, random_state=43)
        # 分割训练集和测试集
        Data_train, Data_test, Label_train, Label_test = train_test_split(X, y, test_size=0.2, random_state=42)
        mean = np.mean(Data_train)
        # std = np.std(Data_train)

        # # 创建C语言格式的数组
        # array_content = f"double mean_std[] = {{{mean:.6f}, {std:.6f}}};"

        # # 写入到txt文件
        # with open('mean_std.txt', 'w') as f:
        #     f.write(array_content)

        # save_to_csv('train_data.csv', Data_train, Label_train)
        save_to_csv('test_data_2.csv', Data_test, Label_test)
        # clf = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
        clf.fit(Data_train, Label_train)
        # # 获取coef_的形状
        # n_intercepts, n_features = clf.coef_.shape

        # # 开始构建数组内容
        # array_content = f"double W[{n_intercepts}][{n_features}] = {{\n"

        # # 遍历每一行
        # for i in range(n_intercepts):
        #     # 将每个数值格式化为保留15位小数
        #     row_values = [f"{clf.coef_[i][j]:.15f}" for j in range(n_features)]
        #     # 用逗号和空格连接数值
        #     row_str = ", ".join(row_values)
        #     # 添加到数组内容中
        #     array_content += f"    {{{row_str}}}"
        #     # 如果不是最后一行，添加逗号
        #     if i < n_intercepts - 1:
        #         array_content += ","
        #     array_content += "\n"

        # # 添加结束括号和分号
        # array_content += "};"

        # 写入文件
        with open('weights.txt', 'w') as f:
            f.write(array_content)
        # support_vectors = clf.support_vectors_
        # n_support = clf.n_support_
        # dual_coef = clf.dual_coef_
        # intercept = clf.intercept_

        # with open("svm_info.txt", 'w') as f:
        #     f.write("支持向量数量（按类别）:\n")
        #     f.write(str(n_support) + "\n\n")
            
        #     f.write("支持向量:\n")
        #     # 逐行写入支持向量
        #     for i, vector in enumerate(support_vectors):
        #         f.write(" ".join(map(str, vector)) + "\n\n")
            
        #     f.write("权重系数:\n")
        #     # 逐行写入权重系数
        #     for i, coef in enumerate(dual_coef):
        #         f.write(f"类别 {i} 的权重系数:\n")
        #         f.write(" ".join(map(str, coef)) + "\n\n")
            
        # # 保存完整的模型信息
        # with open("svm_complete_info.txt", 'w') as f:
        #     f.write("=== 模型基本参数 ===\n")
        #     f.write(f"核函数类型: {clf.kernel}\n")
        #     f.write(f"正则化参数C: {clf.C}\n")
        #     f.write(f"核函数系数gamma: {clf.gamma}\n")
        #     f.write(f"多项式度数degree: {clf.degree}\n\n")
            
            
        #     f.write("=== 决策函数参数 ===\n")
        #     f.write(f"对偶系数: {clf.dual_coef_}\n")
        #     f.write(f"截距项: {clf.intercept_}\n")

        print("训练完成,所需参数gamma:", clf._gamma)
        if GRID_SEARCH:
        # 初始化网格搜索
            grid_search = GridSearchCV(clf, param_grid, cv=5)

            # 执行网格搜索
            grid_search.fit(Data_train, Label_train)
            # 打印最佳参数
            print("Best parameters:", grid_search.best_params_)

            # 打印最佳模型准确率
            print("Best score:", grid_search.best_score_)
        print("测试数据样本")
        print(Data_test[37], Label_test[37])
        # 在测试集上进行预测
        y_pred = clf.predict(Data_test)

        # 输出准确率
        accuracy = accuracy_score(Label_test, y_pred)
        print("预测正确率:", accuracy)
        # cm = plot_confusion_matrix(y_pred, Label_test)
    else:
        folder = get_valid_filename_4csv()
        features, labels, norm_dict = load_and_process(folder)

        print("features shape:", features.shape)
        print("labels shape:", labels.shape)
        n_components = min(PCA_DIM, features.shape[1])  # 确保不会超过原始特征维度
        reduced_features, reduced_labels = apply_pca_by_labels(features, labels, n_components)
        # plot_pca_results(reduced_features, reduced_labels)
        # clf = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
        clf.fit(reduced_features, reduced_labels)
        #测试
        test_folder = get_valid_filename_4csv()
        test_features, test_labels, test_norm_dict = load_and_process(test_folder)

        print("test_features shape:", test_features.shape)
        print("test_labels shape:", test_labels.shape)
        reduced_test_features, reduced_test_labels = apply_pca_by_labels(test_features, test_labels, n_components)

        predictions = clf.predict(reduced_test_features)


        accuracy = accuracy_score(reduced_test_labels, predictions)
        print("预测正确率:", accuracy)
        # cm = plot_confusion_matrix(predictions, reduced_test_labels)
    
    porter = Porter(clf, language='c')#这里可以改变转化语言
    output = porter.export(embed_data=False)
    with open("svm_model.c", 'w') as f:
        f.write(output)
    print("SVM模型已导出为svm_model.c文件")
    cm = plot_confusion_matrix(y_pred, Label_test)
    # print(output)
    
    # compare_predictions(predictions, test_labels)
    