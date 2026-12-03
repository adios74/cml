import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector, min_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    elements_order = np.argsort(feature_vector)
    x_sorted = np.asarray(feature_vector, dtype=float)[elements_order]
    y_sorted = np.asarray(target_vector)[elements_order]

    different_neighbours = x_sorted[:-1] < x_sorted[1:]
    left_sizes = np.flatnonzero(different_neighbours) + 1

    total_size = len(x_sorted)
    left_sizes = left_sizes[left_sizes >= min_leaf]
    left_sizes = left_sizes[total_size - left_sizes >= min_leaf]

    if len(left_sizes) == 0:
        return np.array([]), np.array([]), None, None

    right_sizes = total_size - left_sizes

    left_neighbours = x_sorted[left_sizes - 1]
    right_neighbours = x_sorted[left_sizes]
    thresholds = left_neighbours / 2 + right_neighbours / 2
    rounded = (thresholds < left_neighbours) | (thresholds >= right_neighbours)
    thresholds[rounded] = left_neighbours[rounded]

    ones = np.cumsum(y_sorted)
    left_ones = ones[left_sizes - 1]
    right_ones = ones[-1] - left_ones

    p_left = left_ones / left_sizes
    p_right = right_ones / right_sizes
    g_left = 2 * p_left * (1 - p_left)
    g_right = 2 * p_right * (1 - p_right)

    ginni = -(left_sizes * g_left + right_sizes * g_right) / total_size

    best_index = np.where(ginni >= ginni.max() - 1e-15)[0][0]

    return thresholds, ginni, thresholds[best_index], ginni[best_index]


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        reached_depth_limit = False
        if self._max_depth is not None:
            reached_depth_limit = depth >= self._max_depth

        all_obj_one_class = True
        for i in range(len(sub_y)):
            if sub_y[i] != sub_y[0]:
                all_obj_one_class = False

        too_few_samples = len(sub_y) < self._split_count

        if reached_depth_limit or all_obj_one_class or too_few_samples:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = sorted(ratio, key=ratio.get)
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, self._leaf_count)
            if threshold is None:
                continue
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector <= threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] <= threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]

        if self._feature_types[feature] == "real":
            left = float(x[feature]) <= node["threshold"]
        else:
            left = x[feature] in node["categories_split"]

        if left:
            return self._predict_node(x, node["left_child"])

        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        if self._min_samples_split is None:
            self._split_count = 2
        else:
            self._split_count = self._min_samples_split

        if self._min_samples_leaf is None:
            self._leaf_count = 1
        else:
            self._leaf_count = self._min_samples_leaf

        if isinstance(self._split_count, (float, np.floating)):
            self._split_count = int(np.ceil(self._split_count * len(y)))

        if isinstance(self._leaf_count, (float, np.floating)):
            self._leaf_count = int(np.ceil(self._leaf_count * len(y)))

        self._tree = {}
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
