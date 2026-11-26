import numpy as np

class Individual():
    def __init__(self, func, ub, lb, D, mnd, maxfes):
        self.func = func 
        self.D = D
        self.ub, self.lb = ub, lb
        self.x, self.y = None, None
        self.lss_stagnation_count = 0 # 局所探索で停滞している世代数
        self.std_init = 0.01 
        self.std = self.std_init
        self.h = maxfes/10000
        self.norm = 1
        self.mnd = mnd

        self.is_seed = 0 # ニッチシードかどうか
        self.is_ps = 0 # 局所探索を行うかどうか


    def generate(self): 
        """ランダムな探索空間内に個体を生成"""
        self.x = self.lb + (self.ub - self.lb) * np.random.rand(self.D)
        self.norm_x = (self.x - self.lb)/(self.ub - self.lb)
        self.y = float(np.squeeze(self.func.evaluate(self.x)))
        return self


    def update(self, new_x, new_y): 
        """個体が改善されたときに行う情報の更新"""
        norm_new_x = (new_x - self.lb)/(self.ub - self.lb)
        if np.linalg.norm(norm_new_x - self.norm_x, ord = self.norm) > self.mnd: # updateで解が大きく変動
            self.std = self.std_init
            self.lss_stagnation_count = 0
        self.x, self.y = new_x, new_y
        self.norm_x = norm_new_x


    def set_xy(self, x, y): 
        """外部で生成した新たな個体をセット"""
        self.x, self.y = x, y
        self.norm_x = (self.x - self.lb)/(self.ub - self.lb)


    def local_search(self):
        """局所探索"""
        norm_x1 = np.clip(np.random.normal(self.norm_x, self.std), 0, 1)
        x = (self.ub - self.lb) * norm_x1 + self.lb
        y = float(np.squeeze(self.func.evaluate(x)))
        if y > self.y:
            self.update(x, y)
            self.lss_stagnation_count = 0
            return 1
        else:
            self.lss_stagnation_count += 1
            if self.lss_stagnation_count > self.h:
                self.std /= 5
                self.lss_stagnation_count = 0
                if self.std < 1e-12:
                    self.std = 1e-12
            return 0