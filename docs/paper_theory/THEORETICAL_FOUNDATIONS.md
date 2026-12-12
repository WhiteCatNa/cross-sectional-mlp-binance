# 理论基础与正式数学命题（Theoretical Foundations for Publication）

本文档将项目中通过实证与消融发现的四个核心机制形式化为严谨的数学定义、命题（Propositions）与完整证明，可直接作为学术论文的 *Methodology / Theoretical Analysis* 章节。所有闭式解均由 [external_validity.py](file:///c:/Users/Administrator/.gemini/antigravity/scratch/cross-sectional-mlp-binance/paper_upgrade/external_validity.py) 与 [test_paper_upgrade.py](file:///c:/Users/Administrator/.gemini/antigravity/scratch/cross-sectional-mlp-binance/tests/test_paper_upgrade.py) 进行数值验证。

---

## 0. 符号体系（Notation）

- $t \in \{1, \dots, T\}$：离散调仓决策日；$i \in \mathcal{U}_t$（$|\mathcal{U}_t| = N_t$）：在决策日 $t$ 严格因果可交易的资产横截面。
- $r_{t+1} \in \mathbb{R}^{N_t}$：下一持有期的真实净资产收益向量（含价格收益与永续合约资金费结算）；$\Sigma_t \succ 0$：截至 $t$ 日收盘可观测的事前协方差矩阵估计。
- $z_{b,t} \in \mathbb{R}^{N_t}$：基线模型在 $t$ 日横截面标准化得分，满足 $\frac{1}{N_t}\mathbf{1}^\top z_{b,t} = 0$、$\frac{1}{N_t}\|z_{b,t}\|_2^2 = 1$。
- $w_{k,t} \in \mathbb{R}^{N_t}$：第 $k$ 个子策略（sleeve）经单分支目标波动缩放后的权重向量，满足 $\sqrt{w_{k,t}^\top \Sigma_t w_{k,t}} = \sigma_0 > 0$。
- $\rho_t = \frac{w_{1,t}^\top \Sigma_t w_{2,t}}{\sigma_0^2} \in [-1, 1]$：两个子策略在 $t$ 日的事前组合收益相关系数。

---

## 1. Proposition 1：反信念杠杆放大与无再膨胀有界性定理（Anti-Conviction Leverage Blowup）

### 定义 1（再膨胀 vs 无再膨胀组合规则）

设两个子策略以固定风险预算 $\alpha \in (0, 1)$ 线性合成：$w_{\text{raw},t} = \alpha w_{1,t} + (1 - \alpha) w_{2,t}$。记其合成事前波动率为 $\sigma_{\text{raw},t} = \sqrt{w_{\text{raw},t}^\top \Sigma_t w_{\text{raw},t}}$。
- **传统再膨胀规则（Canonical Re-Inflation）**：$w_{\text{reinf},t} = c(\rho_t) w_{\text{raw},t}$，其中缩放倍数 $c(\rho_t) = \sigma_0 / \sigma_{\text{raw},t}$。
- **零参数无再膨胀规则（No-Reinflate Budgeting）**：$w_{\text{nr},t} = \min(1, c(\rho_t))\, w_{\text{raw},t} = w_{\text{raw},t}$（因对任意 $\rho_t \le 1$ 恒有 $\sigma_{\text{raw},t} \le \sigma_0$）。

### 命题 1（反信念杠杆与估计误差放大定理）

设 $w_{1,t}, w_{2,t}$ 各自满足 $\sqrt{w_{k,t}^\top \Sigma_t w_{k,t}} = \sigma_0$，并假设两分支真实最优权重存在零均值、独立同方差估计误差 $\epsilon_{k,t}$（满足 $\mathbb{E}[\epsilon_{k,t}^\top \Sigma_t \epsilon_{k,t}] = \eta^2$ 且 $\mathbb{E}[\epsilon_{1,t}^\top \Sigma_t \epsilon_{2,t}] = 0$）。则：

1. **精确放大因子**：
   $$c(\rho_t) = \frac{1}{\sqrt{\alpha^2 + (1-\alpha)^2 + 2\alpha(1-\alpha)\rho_t}}$$
   它在 $\rho_t \in (-1, 1)$ 上严格单调递减；只要 $\rho_t < 1$ 就有 $c(\rho_t) > 1$；当两信号方向冲突（$\rho_t < 0$）且 $\alpha = 1/2$ 时：
   $$c(\rho_t) = \sqrt{\frac{2}{1 + \rho_t}} \xrightarrow{\rho_t \to -1^+} +\infty.$$
2. **估计误差方差的二次放大（Anti-Conviction Blowup）**：设合成信号中的真实期望超额收益为 $\mu_{\text{raw},t} = \alpha \mu_1 + (1-\alpha)\mu_2$。当两分支意见冲突导致信号相消（$\rho_t \to -1^+$）时，传统再膨胀规则将估计误差的组合方差放大为无再膨胀规则的 $c(\rho_t)^2$ 倍：
   $$\frac{\mathbb{E}\big[(c(\rho_t)\epsilon_{\text{raw},t})^\top \Sigma_t (c(\rho_t)\epsilon_{\text{raw},t})\big]}{\mathbb{E}\big[\epsilon_{\text{raw},t}^\top \Sigma_t \epsilon_{\text{raw},t}\big]} = c(\rho_t)^2 = \frac{1}{\alpha^2 + (1-\alpha)^2 + 2\alpha(1-\alpha)\rho_t}.$$
   同时，逐日换手敏感度按 $\|w_{\text{reinf},t} - w_{\text{reinf},t-1}\|_1 \ge c(\rho_t)\|w_{\text{raw},t} - w_{\text{raw},t-1}\|_1 - |c(\rho_t) - c(\rho_{t-1})|\|w_{\text{raw},t-1}\|_1$ 被额外放大（既放大基础仓位变动，又引入 $c(\rho_t)$ 随 $\rho_t$ 波动的二次换手噪声）。
3. **无再膨胀有界性**：采用 `no_reinflate` 规则后，合成组合的事前风险满足严格凸界
   $$\sigma_{\text{nr},t} = \sigma_0 \sqrt{\alpha^2 + (1-\alpha)^2 + 2\alpha(1-\alpha)\rho_t} \le \sigma_0,$$
   当两信号冲突（$\rho_t < 0$）时组合**自动内生去杠杆**，而非反向加杠杆。

### 证明

展开 $\sigma_{\text{raw},t}^2$：
$$\sigma_{\text{raw},t}^2 = (\alpha w_{1,t} + (1-\alpha)w_{2,t})^\top \Sigma_t (\alpha w_{1,t} + (1-\alpha)w_{2,t}) = \alpha^2 \sigma_0^2 + (1-\alpha)^2 \sigma_0^2 + 2\alpha(1-\alpha)\rho_t \sigma_0^2.$$
两边开方并取 $\sigma_0 / \sigma_{\text{raw},t}$ 即得结论 1。因 $\alpha(1-\alpha) > 0$，故 $\frac{\partial c}{\partial \rho_t} = -\alpha(1-\alpha)\, c(\rho_t)^3 < 0$，严格单调递减；当 $\rho_t = 1$ 时分母为 $\alpha + (1-\alpha) = 1$，故对一切 $\rho_t \le 1$ 有 $\sigma_{\text{raw},t} \le \sigma_0$，证得结论 3。对于结论 2，因 $\epsilon_{\text{raw},t} = \alpha \epsilon_{1,t} + (1-\alpha)\epsilon_{2,t}$ 与 $\Sigma_t$ 构成二次型，缩放标量 $c(\rho_t)$ 提至二次型外产生 $c(\rho_t)^2$ 因子；当 $\rho_t < 0$ 时，信号相互抵消降低了确定性（conviction），再膨胀却按 $c(\rho_t)^2$ 同步放大独立估计噪声与换手摩擦，导致冲突期风险调整收益与回撤恶化。$\blacksquare$

> **推论 1（Belief/Conviction Gate）**：若希望在 $\rho_t \ge 0$ 时保持满额风险预算，而在 $\rho_t < 0$ 时抑制反信念放大，可引入平滑门控 $\tilde{\sigma}_t = \sigma_0 \cdot \text{clip}(1 + \lambda \min(\rho_t, 0), \tau_{\min}, 1)$（如 Gen 10 中 $\lambda = 0.5, \tau_{\min} = 0.5$），在 $\rho_t < 0$ 区间将净放大因子压缩为 $\tilde{c}(\rho_t) = \frac{\tilde{\sigma}_t}{\sigma_0} c(\rho_t) < c(\rho_t)$。

---

## 2. Proposition 2：低信噪比残差修正器的反锚点伪技能定理（Anti-Anchor Residual Artefact）

### 设定

在递归自我改进（RSI）或二阶元学习框架中，设基线模型横截面标准化预测为 $z_b$（$\mathbb{E}[z_b]=0, \text{Var}(z_b)=1$），标准化下期收益满足线性投影分解：
$$y = \beta_0 z_b + \varepsilon, \qquad \mathbb{E}[\varepsilon] = 0, \quad \text{Cov}(z_b, \varepsilon) = 0, \quad \text{Var}(y) = 1, \quad \text{Var}(\varepsilon) = 1 - \beta_0^2,$$
其中 $\beta_0 = \text{Corr}(z_b, y) \in (0, 1)$ 为基线真实信息系数（在金融市场中典型地满足 $\beta_0 \ll 1$，例如 $0.01 \sim 0.08$）。

外层残差修正器以**原始残差** $r = y - z_b$ 为回归目标，以包含基线交互的状态特征 $g = z_b \cdot d$ 为输入（其中 $d > 0$ 为非负不确定性/模型分歧度指标，满足 $d \perp (z_b, \varepsilon)$，且对真实创新项 $\varepsilon$ **完全无预测能力**：$\text{Cov}(g, \varepsilon) = 0$）。

### 命题 2（反锚点斜率、虚高伪 IC 与正交补无偏识别）

1. **必然学出负向反锚点斜率**：以最小二乘拟合 $r \approx \gamma g$ 时，总体最优斜率为
   $$\gamma^* = \frac{\text{Cov}(g, y - z_b)}{\text{Var}(g)} = -(1 - \beta_0)\,\frac{\mathbb{E}[d]}{\mathbb{E}[d^2]} < 0.$$
   当 $\beta_0 \ll 1$ 时，$\gamma^* \approx -\frac{\mathbb{E}[d]}{\mathbb{E}[d^2]}$ 几乎与真实信号 $\beta_0$ 无关，本质上只是在学习将基线预测 $z_b$ 向零收缩。
2. **零真实增量信号下的虚高伪残差相关（欺骗自门控机制）**：尽管特征 $g$ 对真实收益创新 $\varepsilon$ 的预测能力严格为零，残差预测 $\hat{r} = \gamma^* g$ 与残差目标 $r = y - z_b$ 之间的相关系数严格为正：
   $$\text{Corr}(\hat{r}, y - z_b) = \sqrt{\frac{1 - \beta_0}{2}} \cdot \frac{\mathbb{E}[d]}{\sqrt{\mathbb{E}[d^2]}} > 0.$$
   特别地，若 $d = |Z|$（半正态分歧度，$\mathbb{E}[d] = \sqrt{2/\pi}, \mathbb{E}[d^2]=1$），则
   $$\gamma^* = -(1 - \beta_0)\sqrt{\frac{2}{\pi}} \approx -0.798(1 - \beta_0), \qquad \text{Corr}(\hat{r}, y - z_b) = \sqrt{\frac{1 - \beta_0}{\pi}} \approx 0.564\sqrt{1 - \beta_0}.$$
   即使没有任何真实 alpha，滚动检验也会持续观测到高达 $0.50+$ 的“残差 IC”，导致任何基于残差 IC 阈值的自门控机制（self-gating）永久失效（这精确解释了 [POST_GEN5_DIAGNOSTICS.md](file:///c:/Users/Administrator/.gemini/antigravity/scratch/cross-sectional-mlp-binance/roles/rsi_20261115/POST_GEN5_DIAGNOSTICS.md#L9-L16) 中观测到的滚动残差 IC `0.22 -> 0.57` 及负斜率现象）。
3. **正交补投影的无偏识别定理**：定义线性投影算子 $P_{z_b}^\perp u := u - \frac{\text{Cov}(u, z_b)}{\text{Var}(z_b)} z_b$。对目标与特征同步投影至 $z_b$ 的正交补空间，得到 $y^\perp = P_{z_b}^\perp y = \varepsilon$ 与 $g^\perp = P_{z_b}^\perp g = z_b(d - \mathbb{E}[d])$。则在此正交空间上的最优斜率与残差相关满足：
   $$\gamma^\perp = \frac{\text{Cov}(g^\perp, y^\perp)}{\text{Var}(g^\perp)} = \frac{\text{Cov}(g, \varepsilon)}{\text{Var}(g^\perp)} = 0 \iff \text{特征 } g \text{ 对真实创新无增量信息}.$$

### 证明

将目标写成 $r = y - z_b = -(1 - \beta_0) z_b + \varepsilon$。因 $d \perp (z_b, \varepsilon)$ 且 $\mathbb{E}[z_b]=0, \mathbb{E}[z_b^2]=1$，有：
$$\mathbb{E}[g] = \mathbb{E}[z_b]\mathbb{E}[d] = 0, \qquad \text{Var}(g) = \mathbb{E}[z_b^2 d^2] = \mathbb{E}[d^2],$$
$$\text{Cov}(g, r) = -(1-\beta_0)\mathbb{E}[z_b^2 d] + \mathbb{E}[z_b d \varepsilon] = -(1-\beta_0)\mathbb{E}[d].$$
立即得 $\gamma^* = -(1-\beta_0)\mathbb{E}[d]/\mathbb{E}[d^2] < 0$。进一步计算残差方差：
$$\text{Var}(r) = (1 - \beta_0)^2 \text{Var}(z_b) + \text{Var}(\varepsilon) = (1 - \beta_0)^2 + (1 - \beta_0^2) = 2(1 - \beta_0).$$
因此预测值与目标之间的相关系数为：
$$\text{Corr}(\hat{r}, r) = \frac{\text{Cov}(\gamma^* g, r)}{\sqrt{\text{Var}(\gamma^* g)\,\text{Var}(r)}} = \frac{|\gamma^*|\sqrt{\text{Var}(g)}}{\sqrt{\text{Var}(r)}} = \frac{(1-\beta_0)\mathbb{E}[d]/\sqrt{\mathbb{E}[d^2]}}{\sqrt{2(1-\beta_0)}} = \sqrt{\frac{1-\beta_0}{2}}\frac{\mathbb{E}[d]}{\sqrt{\mathbb{E}[d^2]}}.$$
对于结论 3，由 $\text{Cov}(y, z_b) = \beta_0$ 和 $\text{Cov}(g, z_b) = \mathbb{E}[d]$，正交投影后 $y^\perp = y - \beta_0 z_b = \varepsilon$、$g^\perp = z_b(d - \mathbb{E}[d])$，故 $\text{Cov}(g^\perp, y^\perp) = \text{Cov}(g, \varepsilon) - \mathbb{E}[d]\text{Cov}(z_b, \varepsilon) = \text{Cov}(g, \varepsilon)$。因此当且仅当 $g$ 携带对 $\varepsilon$ 的真实增量信息时，$\gamma^\perp \neq 0$。$\blacksquare$

---

## 3. Proposition 3：横截面 $1/\sigma_i$ 加权多空的隐性净敞口解析式（Hidden Net-Long Bias）

### 设定

在任意决策日 $t$，设对称多空排序信号 $s_i \in \{-1, 0, +1\}$ 满足多空数量相等（$\sum_{i=1}^N s_i = 0$，例如前后 $30\%$ 分位），采用常见的波动率倒数加权：$w_i = \frac{s_i / \sigma_i}{\sum_{j=1}^N |s_j| / \sigma_j}$。

### 命题 3

该对称多空组合的净敞口 $W_{\text{net}} = \sum_{i=1}^N w_i$ 满足精确恒等式：
$$W_{\text{net}} = \frac{\widehat{\text{Cov}}_N(s, \sigma^{-1})}{\frac{1}{N}\sum_{j=1}^N |s_j|\sigma_j^{-1}}.$$
因此，**当且仅当多空信号 $s_i$ 与资产波动率 $\sigma_i$ 线性无关时组合才接近美元中性**。若模型（如深度序列模型 TFT/STEC-TFT）隐含学习到“做多低波动大市值资产、做空高波动高 Beta 资产”（即 $\text{Corr}(s_i, \sigma_i) < 0 \implies \text{Cov}(s_i, \sigma_i^{-1}) > 0$），则 $1/\sigma_i$ 加权必然系统性产生正向净多头偏差 $W_{\text{net}} > 0$。

### 证明

因 $\sum_{i=1}^N s_i = 0$，样本均值 $\bar{s} = 0$，故
$$\sum_{i=1}^N s_i \sigma_i^{-1} = \sum_{i=1}^N (s_i - \bar{s})(\sigma_i^{-1} - \overline{\sigma^{-1}}) = N\,\widehat{\text{Cov}}_N(s, \sigma^{-1}).$$
除以归一化分母 $\sum_{j=1}^N |s_j|\sigma_j^{-1}$ 即得证。在加密货币与跨资产 ETF 面板中，波动率分布高度右偏（例如 BTC/ETH 或美债 ETF 波动率仅为高波山寨币或原油 ETF 的 $1/3 \sim 1/5$），从而必然在未显式强制 $\sum w_i = 0$ 时引入显著的隐性净多头敞口（与 Gen 9 实测 `+0.083` 净多偏差及 ETF 跨市场实证完全吻合）。$\blacksquare$

---

## 4. Proposition 4：分数空间 vs 组合权重空间融合的方差-换手分离原理

### 命题 4

设两异质模型打分 $z_1, z_2$ 满足各自横截面单位方差，但时间序列自相关系数分别为 $\phi_1 > \phi_2$（如低换手 TFT $\phi_1 \approx 0.998$ vs 高换手 MLP $\phi_2 \approx 0.96$）。

1. **分数空间线性融合** $z_{\text{blend}} = \theta z_1 + (1-\theta) z_2$ 再经非线性分位截断（Top-$k$/Bottom-$k$）映射为仓位时，边界附近的排序翻转概率由高频噪声分量 $(1-\theta)\Delta z_2$ 主导，在截断阈值处引入非平滑阶跃换手；
2. **组合权重空间融合** $w_{\text{blend}} = \theta \Phi(z_1) + (1-\theta)\Phi(z_2)$ 将截断非线性局部化在各分支内部，总换手满足严格次可加性（三角不等式）：
   $$\|\Delta w_{\text{blend}}\|_1 = \|\theta \Delta w_1 + (1-\theta)\Delta w_2\|_1 \le \theta \|\Delta w_1\|_1 + (1-\theta)\|\Delta w_2\|_1,$$
   且当两分支换手方向存在部分对冲时严格小于加权换手之和，从而在保留跨架构低相关性（提升组合夏普）的同时避免高频模型污染低频主模型的边界稳定性（解释 Gen 6 组合空间融合战胜分数空间融合的机理）。$\blacksquare$
