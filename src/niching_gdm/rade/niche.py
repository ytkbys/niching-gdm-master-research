import numpy as np
import random
from scipy.spatial.distance import cdist

class Niche():
    def __init__(self, ub, lb, fes, maxfes, Individuals, max_fitness, min_fitness, norm, mnd, radius, threshold):
        self.ub = ub
        self.lb = lb    
        self.Individuals = Individuals # individualクラスのリスト
        self.population = np.array([ind.x for ind in Individuals])
        self.fitness = np.array([ind.y for ind in Individuals])
        self.m = len(self.population) # 集団数
        self.fes = fes
        self.maxfes = maxfes
        self.D = len(self.population[0]) 
        self.norm = norm
        self.metric = 'cityblock'
        if self.fes < self.maxfes/2: self.is_early_stage = 1
        else: self.is_early_stage = 0
        self.max_fitness = max_fitness
        self.min_fitness = min_fitness
        self.mnd = mnd
        self.radius = radius
        self.F, self.CR = 0.9, 0.5
        self.threshold = threshold

        self.sort()

        if not self.is_early_stage:
            self.delete_by_threshold()
    
    def sort(self):
        """評価値の順に個体を並び替える"""
        order = np.argsort(self.fitness)[::-1]
        self.population = self.population[order]
        self.fitness = self.fitness[order]
        self.Individuals = [self.Individuals[i] for i in order]
        max_idx = np.argmax(self.fitness)
        self.seed = self.population[max_idx] # ニッチの最良個体
        self.seed_fitness =  self.fitness[max_idx] 
        for i, ind in enumerate(self.Individuals):
            if i == max_idx: ind.is_seed = 1
            else: ind.is_seed = 0


    def select_potential_solution(self):
        """上位50%の解からPSを選択"""
        norm_pop = np.array([ind.norm_x for ind in self.Individuals])
        self.dist_matrix = cdist(norm_pop, norm_pop, metric=self.metric)

        selected_indices = [0]
        for i in range(min(round(self.m * 0.5), sum(self.fitness > self.threshold))):
            if np.all(self.dist_matrix[selected_indices] > self.mnd, axis = 0)[i]:
                selected_indices.append(i)
        
        past_ps_indices = [] # 前回PSだが今回PSでない個体のインデックス
        current_ps_indices = [] # 前回PSでないが今回PSの個体のインデックス
        for i in range(self.m):
            if i not in selected_indices:
                if self.Individuals[i].is_ps:
                    past_ps_indices.append(i)
                self.Individuals[i].is_ps = 0
            else:
                if not self.Individuals[i].is_ps:
                    current_ps_indices.append(i)
                self.Individuals[i].is_ps = 1

        dist_matrix = self.dist_matrix[current_ps_indices][:, past_ps_indices]
        if dist_matrix.size != 0:
            for i in range(len(current_ps_indices)):
                if np.min(dist_matrix[i]) < self.mnd:
                    j = np.argmin(dist_matrix[i])
                    if self.Individuals[current_ps_indices[i]].std > self.Individuals[past_ps_indices[j]].std:
                        self.Individuals[current_ps_indices[i]].std = self.Individuals[past_ps_indices[j]].std # 標準偏差パラメータの継承
                        self.Individuals[current_ps_indices[i]].lss_stagnation_count = self.Individuals[past_ps_indices[j]].lss_stagnation_count
        


    def delete_by_threshold(self):
        """評価値未満の個体を削除"""
        norm_pop = np.array([ind.norm_x for ind in self.Individuals])
        self.dist_matrix = cdist(norm_pop, norm_pop, metric=self.metric)
        delete_indices = []
        for i in range(self.m):
            if self.fitness[i] < self.threshold and self.dist_matrix[0][i] > self.radius:
                delete_indices.append(i)
        self.population = np.delete(self.population, delete_indices, axis = 0)
        self.fitness = np.delete(self.fitness, delete_indices)
        self.Individuals = [ind for i, ind in enumerate(self.Individuals) if i not in delete_indices]
        self.m = len(self.Individuals)


    def current_to_pbest_1(self, i):
        pbest = self.population[np.random.randint(max(2, round(self.m * 0.25)))]
        nrind = random.sample(range(1, self.m), 2)
        while i in nrind:
            nrind = random.sample(range(1, self.m), 2)
        nr1 = self.population[nrind[0]]
        nr2 = self.population[nrind[1]]
        v = self.population[i] + self.F * (pbest - self.population[i]) + self.F * (nr1 - nr2)
        return v
    
    def rand_1(self, i):
        nrind = random.sample(range(0, self.m), 3)
        while i in nrind:
            nrind = random.sample(range(0, self.m), 3)
        nr1 = self.population[nrind[0]]
        nr2 = self.population[nrind[1]]
        nr3 = self.population[nrind[2]]
        v = nr1 + self.F * (nr2 - nr3)
        return v
    
    def crossover(self, x, v):
        l_rand = np.random.randint(0, self.D)
        o = np.copy(x)
        for l in range(self.D): 
            if (np.random.rand() < self.CR) or (l == l_rand):
                o[l] = v[l]
        o = np.clip(o, self.lb, self.ub)
        return o


    def generate_offspring(self): 
        """子個体を生成"""
        self.offspring = np.zeros([self.m, self.D])
        self.offspring_fitness = np.zeros(self.m)
        for i in range(self.m):
            # 探索序盤
            if self.is_early_stage: 
                v = self.rand_1(i)
                o = self.crossover(self.population[i], v)
            # 探索終盤
            else: 
                v = self.current_to_pbest_1(i)
                o = self.crossover(self.population[i], v)
            self.offspring[i] = o


    def generate_individual(self, add_count):
        """ニッチ内に追加する個体を生成"""
        add_pop = np.zeros([add_count, self.D])
        for i in range(add_count):
            if self.is_early_stage:
                sigma = 0.1
            else:
                sigma = min(self.radius, 0.01)
            r = np.random.randint(self.m)
            norm_seed = self.Individuals[r].norm_x
            norm_o = np.clip(np.random.normal(norm_seed, sigma), 0, 1)
            o = (self.ub - self.lb) * norm_o + self.lb
            add_pop[i] = o
        return add_pop
    

    def select(self): 
        """探索の前後半で異なる選択を行う"""
        if self.is_early_stage:
            dist_matrix = cdist(self.population, self.offspring, metric=self.metric)
            closest_indices = np.argmin(dist_matrix, axis = 0)
            for j in range(len(self.offspring)):
                if self.offspring_fitness[j] > self.fitness[closest_indices[j]]: 
                    self.population[closest_indices[j]] = self.offspring[j]
                    self.fitness[closest_indices[j]] = self.offspring_fitness[j]
                    self.Individuals[closest_indices[j]].update(self.offspring[j], self.offspring_fitness[j])
                    dist_matrix[closest_indices[j]] = np.linalg.norm(self.offspring - self.population[closest_indices[j]], ord = self.norm, axis = 1)
                    closest_indices = np.argmin(dist_matrix, axis = 0)
            self.sort()
        else:
            for i in range(self.m):
                if self.offspring_fitness[i] > self.fitness[i]:
                        self.population[i] = self.offspring[i]
                        self.fitness[i] = self.offspring_fitness[i]
                        self.Individuals[i].update(self.offspring[i], self.offspring_fitness[i])
            self.sort()



    def delete_best(self):
        """評価値の一番良い個体とその周辺を削除"""
        data = (self.population - self.lb) / (self.ub - self.lb)
        dist_list = np.linalg.norm(data - data[0], ord = self.norm, axis = 1)
        delete_indices = np.where(dist_list < self.mnd/2)[0] # mnd/2以内の個体を削除
        self.population = np.delete(self.population, delete_indices, axis = 0)
        self.fitness = np.delete(self.fitness, delete_indices)
        self.Individuals = [self.Individuals[i] for i in range(self.m) if i not in delete_indices]
        self.m -= len(delete_indices)
        if self.m != 0: self.sort()
        return len(delete_indices)


    def delete_by(self, delete_indices):
        """インデックスで指定した個体を削除"""
        self.population = np.delete(self.population, delete_indices, axis = 0)
        self.fitness = np.delete(self.fitness, delete_indices)
        self.Individuals = [self.Individuals[i] for i in range(self.m) if i not in delete_indices]
        self.m -= len(delete_indices)
        self.sort()


    def delete(self):
        """評価値の一番悪い個体を削除"""
        idx = np.argmin(self.fitness)
        self.population = np.delete(self.population, idx, axis = 0)
        self.fitness = np.delete(self.fitness, idx)
        del self.Individuals[idx]
        self.m -= 1

    def add(self, inds, add_count):
        """生成した新しい個体をニッチ内に追加"""
        pop = np.array([ind.x for ind in inds])
        fit = np.array([ind.y for ind in inds])
        self.population = np.vstack((self.population, pop))
        self.fitness = np.hstack((self.fitness, fit))
        self.Individuals += inds
        self.m += add_count
        self.sort()