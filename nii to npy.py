import math
from decimal import Decimal, getcontext, ROUND_HALF_EVEN

def load_data():
    """
    加载输入数据。
    第一行包含n和k。
    接下来的n行包含基站的x和y坐标。
    """
    try:
        n_str, k_str = input().split()
        n = int(n_str)
        k = int(k_str)
        data_points =
        for _ in range(n):
            x, y = map(float, input().split())
            data_points.append((x, y))
        return n, k, data_points
    except EOFError:
        return None, None, None

def euclidean_distance(p1, p2):
    """
    计算两点之间的欧几里得距离。
    """
    return math.sqrt((p1 - p2)**2 + (p1 - p2)**2)

def kmeans_cluster(data_points, k, max_iterations=100, tolerance=1e-6):
    """
    实现K-Means聚类算法。
    初始化质心为前k个数据点。
    """
    centroids = data_points[:k]
    clusters = [ for _ in range(k)]
    
    for iteration in range(max_iterations):
        # 1. 分配步骤
        clusters = [ for _ in range(k)]
        for point in data_points:
            distances = [euclidean_distance(point, c) for c in centroids]
            cluster_index = distances.index(min(distances))
            clusters[cluster_index].append(point)
        
        # 2. 更新步骤
        new_centroids =
        total_centroid_movement = 0
        for i, cluster in enumerate(clusters):
            if not cluster:
                # 保持质心不变如果聚类为空
                new_centroids.append(centroids[i])
                continue
            
            x_sum = sum(p for p in cluster)
            y_sum = sum(p for p in cluster)
            new_c = (x_sum / len(cluster), y_sum / len(cluster))
            total_centroid_movement += euclidean_distance(centroids[i], new_c)
            new_centroids.append(new_c)
        
        centroids = new_centroids
        
        # 3. 收敛检查
        if total_centroid_movement < tolerance:
            print(f"Algorithm converged after {iteration + 1} iterations.")
            break
            
    final_assignments =
    for point in data_points:
        distances = [euclidean_distance(point, c) for c in centroids]
        cluster_index = distances.index(min(distances))
        final_assignments.append(cluster_index)
        
    return centroids, final_assignments, clusters

def calculate_silhouette_score(data_points, clusters, assignments, k):
    """
    计算每个点的轮廓系数，并返回平均值。
    """
    silhouette_scores =
    for i, point in enumerate(data_points):
        cluster_idx = assignments[i]
        current_cluster = clusters[cluster_idx]
        
        # 计算a(i) - 自身聚类内平均距离
        if len(current_cluster) <= 1:
            a_i = 0.0
        else:
            intra_dists = [euclidean_distance(point, p) for p in current_cluster if p!= point]
            a_i = sum(intra_dists) / len(intra_dists)
            
        # 计算b(i) - 最近相邻聚类平均距离
        min_b_i = float('inf')
        
        other_clusters = [c for idx, c in enumerate(clusters) if idx!= cluster_idx and len(c) > 0]
        
        if not other_clusters:
            b_i = 0.0
        else:
            for other_cluster in other_clusters:
                inter_dists = [euclidean_distance(point, p) for p in other_cluster]
                avg_dist = sum(inter_dists) / len(inter_dists)
                if avg_dist < min_b_i:
                    min_b_i = avg_dist
            b_i = min_b_i

        # 计算s(i)
        if max(a_i, b_i) == 0:
            s_i = 0.0
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
        
        silhouette_scores.append(s_i)
        
    avg_silhouette = sum(silhouette_scores) / len(silhouette_scores)
    
    return avg_silhouette, silhouette_scores

def round_half_even(value, precision=4):
    """
    使用Decimal模块实现RoundingMode.HALF_EVEN舍入。
    """
    getcontext().rounding = ROUND_HALF_EVEN
    # 转换为字符串以避免浮点精度问题
    d_value = Decimal(str(value))
    # 创建舍入模式的模板
    quantizer = Decimal('0.' + '0' * precision)
    # quantize方法执行舍入
    return d_value.quantize(quantizer)

def format_output(centroids, avg_silhouette):
    """
    格式化输出结果，并应用HALF_EVEN舍入。
    """
    rounded_centroids =
    for c in centroids:
        rounded_x = round_half_even(c)
        rounded_y = round_half_even(c)
        rounded_centroids.append((rounded_x, rounded_y))
    
    rounded_avg_silhouette = round_half_even(avg_silhouette, precision=2)
    
    print(f"平均轮廓系数: {rounded_avg_silhouette}")
    print("聚类中心:")
    for c in rounded_centroids:
        print(f"({c}, {c})")

if __name__ == "__main__":
    n, k, data = load_data()
    if data:
        print(f"输入: n={n}, k={k}")
        
        centroids, assignments, clusters = kmeans_cluster(data, k)
        
        avg_silhouette, silhouette_scores = calculate_silhouette_score(data, clusters, assignments, k)
        
        print("\n输出:")
        format_output(centroids, avg_silhouette)
        
        # 示例2的验证点
        if n == 4 and k == 2 and data == (1,0):
             # 找到C(1,0)的轮廓系数
            c_index = data.index((1,0))
            a_c = calculate_silhouette_score([(1,0)], [[(1,0), (10,10)]], , 1)
            b_c = calculate_silhouette_score([(1,0)], [[(1,0)], [(0,0), (0,1)]], , 1)