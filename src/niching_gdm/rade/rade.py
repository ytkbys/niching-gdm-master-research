from .niche import Niche
from .individual import Individual

import numpy as np
from scipy.spatial.distance import cdist
import copy

class RaDE():
    NORM = 1  # ノルム
    METRIC = 'cityblock'  # 距離指標
    THRESHOLD_K = 4  # 閾値計算(calculate_threshold)で使用する係数
    MND_DIVISOR = 60  # 近傍距離 mnd = D / MND_DIVISOR
    H_DIVISOR = 10000  # 停滞判定 h = maxfes / H_DIVISOR

    def __init__(self, func, D, maxfes, ub, lb, M = 500, N = 25):
        self.D = D
        self.mnd = self.D / self.MND_DIVISOR # 近傍距離
        self.func = func  # 目的関数
        self.M = M  # 母集団サイズ
        self.N = N  # ニッチの数
        self.fes = 0  # 評価回数
        self.maxfes = maxfes  # 最大評価回数
        self.ub = np.asarray(ub, dtype=float)  # 設計変数の上限
        self.lb = np.asarray(lb, dtype=float)  # 設計変数の下限
        self.seeds = None # 代表解(ニッチ形成後はニッチ内の最良解が代表解となる)
        self.seeds_fitness = None # 代表解の評価値
        self.niches_list = None

        # 集団を初期化
        self.population, self.fitness, self.Individuals = self.generate_population()
        self.h = self.maxfes / self.H_DIVISOR
        self.N_init = self.N
        self.num = self.M // self.N

        self.min_fitness = min(self.fitness)
        self.max_fitness = max(self.fitness)
        self.local_search_count = 0 # 局所探索で使用した評価回数

        self.expected_max_fitness = None
        self.stagnation_count = 0
        self.past_max_fitness = max(self.fitness)

        self.solution_archive = []
        self.solution_fitness_archive = []


    def generate_population(self):
        """ 初期集団を生成するメソッド """
        Individuals = [Individual(self.func, self.ub, self.lb, self.D, self.mnd, self.maxfes).generate() for _ in range(self.M)]
        population = np.array([ind.x for ind in Individuals])
        fitness = np.array([ind.y for ind in Individuals])
        self.fes += self.M

        return population, fitness, Individuals


    def select_seeds(self): 
        """ ニッチの中心になる個体をD_RaDで選択 """
        data = (self.population - self.lb) / (self.ub - self.lb)
        self.dist_matrix = cdist(data, data, metric=self.METRIC)
        delete_indices = np.where(self.fitness < self.calculate_threshold())[0]
        unselected_indices = set(range(self.M)) - set(delete_indices)
        if len(unselected_indices) == 0:
            self.N = 0
            return 
        
        dist_matrix = self.dist_matrix[list(unselected_indices)][:, list(unselected_indices)]
        sigma = np.max(dist_matrix)
        max_indices = np.array(np.where(dist_matrix == sigma))[:, 0]

        if self.N == 1 or self.M == 1 or sigma == 0: # ニッチを形成しない
            self.radius = sigma
            self.N = 1
            self.seeds = np.array([self.population[0]])
            self.seeds_fitness = np.array([self.fitness[0]])
            self.selected_indices = [0]
            return 
        
        idx1 = list(unselected_indices)[max_indices[0]]
        idx2 = list(unselected_indices)[max_indices[1]]
        selected_indices = [idx1, idx2]
        sigma_list = [sigma, sigma]
        unselected_indices.remove(idx1)
        unselected_indices.remove(idx2)
        shortest_distances_list = np.min(self.dist_matrix[list(unselected_indices)][:, selected_indices], axis=1)

        while len(sigma_list) < self.N and len(sigma_list) < self.M - len(delete_indices): 
            max_idx = np.argmax(shortest_distances_list)
            sigma = shortest_distances_list[max_idx]
            if sigma == 0: break # ニッチがN個できる前にニッチ同士の距離が0になったらニッチ形成を中断
            new_idx = list(unselected_indices)[max_idx]
            selected_indices.append(new_idx)
            unselected_indices.remove(new_idx)
            sigma_list.append(sigma)
            new_distances = self.dist_matrix[list(unselected_indices), new_idx]
            shortest_distances_list = np.delete(shortest_distances_list, max_idx)
            shortest_distances_list = np.minimum(shortest_distances_list, new_distances)
        
        self.radius = sigma_list[-1] 
        self.N = len(selected_indices)
        self.seeds = self.population[selected_indices]
        self.seeds_fitness = self.fitness[selected_indices]
        self.selected_indices = selected_indices
        return
        
        

    def generate_niches(self):
        """ニッチを生成するメソッド"""
        self.N = self.N_init
        self.niches_list = []
        self.select_seeds()
        if self.N == 0: return
        dist_to_seeds = self.dist_matrix[:, self.selected_indices]
        niche_allocation = np.argmin(dist_to_seeds, axis=1)
        niche_population_num = np.array([len(self.population[niche_allocation == i])for i in range(self.N)])
        for i in range(self.N):
            indices = np.where(niche_allocation == i)[0]
            self.niches_list.append(Niche(self.ub, 
                                            self.lb, 
                                            self.fes, 
                                            self.maxfes,
                                            [self.Individuals[j] for j in indices],
                                            self.max_fitness, 
                                            self.min_fitness,  
                                            self.NORM,
                                            self.mnd,
                                            self.radius,
                                            self.calculate_threshold()))

        
        self.merge_niches() # ニッチシードが近いニッチをマージ
        self.merge_niches2() # 母集団が少ないニッチをマージ

        for i in range(self.N): # 母集団が多いニッチから削除
            if self.niches_list[i].m > self.num :
                self.niches_list[i].delete() 

        for i in range(self.N): # 母集団が少ないニッチに追加
            if self.niches_list[i].m < self.num:
                add_pop = self.niches_list[i].generate_individual(1)
                add_fit = float(np.squeeze(self.func.evaluate(add_pop[0])))
                ind = Individual(self.func, self.ub, self.lb, self.D, self.mnd, self.maxfes)
                ind.set_xy(add_pop[0], add_fit)
                self.niches_list[i].add([ind], 1)
                self.fes += 1
        
        niche_population_num = np.array([self.niches_list[i].m for i in range(self.N)])
        while self.N * self.num < sum(niche_population_num): # 母集団が増えすぎた場合
            for i in range(self.N):
                if self.niches_list[i].m > self.num:
                    self.niches_list[i].delete()
                    niche_population_num[i] -= 1
        
        niche_population_num = np.array([self.niches_list[i].m for i in range(self.N)])
        self.M = int(sum(niche_population_num))
        self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
        self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])


    def merge_niches(self):
        """ニッチシードの距離が近い場合、マージする"""
        if self.N > 1:
            self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
            self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])
            norm_seeds = (self.seeds - self.lb)/(self.ub - self.lb)
            dist_matrix = cdist(norm_seeds,  norm_seeds, metric=self.METRIC)
            x,y = np.where((dist_matrix > 0) & (dist_matrix < self.mnd)) # ニッチシードの距離がmndより小さい
            pairs = np.array([(min(xi, yi), max(xi, yi)) for xi, yi in zip(x, y)])
            pairs = np.unique(pairs, axis = 0)
            delete_indices = []
            target_indices = []
            for pair in pairs:
                if (not pair[0] in delete_indices) and (not pair[1] in delete_indices):
                    if self.seeds_fitness[pair[0]] < self.seeds_fitness[pair[1]]:
                        delete_indices.append(pair[0])
                        target_indices.append(pair[1])
                    else:
                        delete_indices.append(pair[1])
                        target_indices.append(pair[0])

            # マージ作業
            for i in range(len(delete_indices)):
                inds = self.niches_list[delete_indices[i]].Individuals
                count = self.niches_list[delete_indices[i]].m
                self.niches_list[target_indices[i]].add(inds, count)
                self.niches_list[delete_indices[i]] = None
            
            self.niches_list = [niche for niche in self.niches_list if not niche is None]
            self.N = len(self.niches_list)
    
    
    def merge_niches2(self):
        """少数母集団のニッチを近くのニッチシードにマージする"""
        if self.N > 1:
            self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
            self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])
            dist_matrix = cdist(self.seeds, self.seeds, metric=self.METRIC)
            np.fill_diagonal(dist_matrix, np.inf)
            for i in range(self.N):
                if self.niches_list[i].m < 4 and min(dist_matrix[i]) != np.inf:
                    target = np.argmin(dist_matrix[i])
                    inds = self.niches_list[i].Individuals
                    count = self.niches_list[i].m
                    self.niches_list[target].add(inds, count)
                    self.niches_list[i] = None
                    dist_matrix[i] = np.inf
                    dist_matrix[:, i] = np.inf

            self.niches_list = [niche for niche in self.niches_list if not niche is None]
            self.N = len(self.niches_list)


    def calculate_threshold(self):
        """閾値計算"""
        if self.is_early_stage:
            return self.min_fitness
        else :
            return self.min_fitness + (max(self.max_fitness, max(self.seeds_fitness)) - self.min_fitness) * (1 - np.exp(-self.THRESHOLD_K * (self.fes - self.maxfes/2)/(self.maxfes/2)))/(1 - np.exp(-self.THRESHOLD_K))


    def local_search(self):
        """ローカルサーチ戦略"""        
        for i in range(self.N):
            for j in range(self.niches_list[i].m):
                if self.niches_list[i].Individuals[j].is_ps:
                    is_improved = self.niches_list[i].Individuals[j].local_search()
                    if is_improved:
                        self.niches_list[i].population[j] = self.niches_list[i].Individuals[j].x
                        self.niches_list[i].fitness[j] = self.niches_list[i].Individuals[j].y
                    self.fes += 1
                    self.local_search_count += 1
                    self.niches_list[i].sort()
        self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
        self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])


    def convergence_check(self): 
        """収束判定を行うメソッド"""
        if self.expected_max_fitness is None:
            current_max_fitness = max(self.seeds_fitness)
            i = np.argmax(self.seeds_fitness)
            if 0 < current_max_fitness - self.past_max_fitness < 1e-9:
                self.stagnation_count += 1
            elif current_max_fitness - self.past_max_fitness < 1e-9 and self.stagnation_count > 0:
                self.stagnation_count += 1
            else:
                self.stagnation_count = 0
            if self.stagnation_count > self.h:
                self.delete_niche([i])
                self.expected_max_fitness = current_max_fitness
            self.past_max_fitness = current_max_fitness
            delete_indices = []
            self.delete_niche(delete_indices)
        else:
            delete_indices = []
            for i in range(self.N):
                if self.expected_max_fitness - self.niches_list[i].Individuals[0].y < 1e-6: # sigmaが1e-12になったとき, 解が50回停滞したとき
                    delete_indices.append(i)
            self.delete_niche(delete_indices)


    def delete_niche(self, indices): 
        """ニッチを削除して解アーカイブに追加するメソッド"""
        add_count = 0
        for i in indices:
            self.solution_archive.append(self.seeds[i])
            self.solution_fitness_archive.append(self.seeds_fitness[i])
            add_count += self.niches_list[i].delete_best() #  最良ニッチの最良個体とその周辺個体削除
        remaining_indices = [i for i in range(self.N) if self.niches_list[i].m != 0]
        self.N = len(remaining_indices)
        self.niches_list = [niche for i, niche in enumerate(self.niches_list) if i in remaining_indices]
        self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
        self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])
        if self.N == 0: return
        self.M -= add_count


    def evaluate_offspring(self, list_num):
        """子供を評価するメソッド"""
        for i in range(self.niches_list[list_num].m): 
            y = float(np.squeeze(self.func.evaluate(self.niches_list[list_num].offspring[i])))
            self.niches_list[list_num].offspring_fitness[i] = y
        self.fes += self.niches_list[list_num].m


    def differential_evolution(self):
        for i in range(self.N):
            self.niches_list[i].select_potential_solution()
            if self.niches_list[i].m >= 4:
                self.niches_list[i].generate_offspring()
                self.evaluate_offspring(i)
                self.niches_list[i].select()
        self.seeds = np.array([self.niches_list[i].seed for i in range(self.N)])
        self.seeds_fitness = np.array([self.niches_list[i].seed_fitness for i in range(self.N)])


    def convert_to_population(self):
        """Nicheクラスからpopulationリスト生成"""
        population = self.niches_list[0].population
        fitness = self.niches_list[0].fitness
        Individuals = copy.deepcopy(self.niches_list[0].Individuals)
        for i in range(1, self.N):
            population = np.vstack([population, self.niches_list[i].population])
            fitness = np.hstack([fitness, self.niches_list[i].fitness])
            Individuals += self.niches_list[i].Individuals
        self.population =  population
        self.fitness = fitness
        self.Individuals = Individuals


    def optimize(self):
        while self.fes < self.maxfes:
            if self.fes < self.maxfes/2:
                self.is_early_stage = 1
            else:
                self.is_early_stage = 0

            self.generate_niches()
            if self.N == 0: break

            self.differential_evolution()
            self.local_search()
            if self.fes > self.maxfes: break

            self.convergence_check()
            if self.N == 0: break

            self.convert_to_population()
            self.M = len(self.population)

            if max(self.fitness) > self.max_fitness:
                self.max_fitness = max(self.fitness)
            if self.is_early_stage:
                self.min_fitness = min(self.fitness)            