# Multi-Asset Pricer

## Brownian bridge
* For time, $t \in (0, T)$: $B_t = W_t - \frac{t}{T} W_T$ and $B_0 = B_T = 0$
  
Note: $\text{cov}(W_t, W_T) = t$, then

$E(B_t) = 0$,

$\text{Var}(B_t) = t+(\frac{t}{T})^2T - 2 \frac{t}{T} t = t - \frac{t^2}{T}$

$\text{cov}(B_s, B_t) = \text{min}(s,t) - \frac{st}{T}$

* Conditional probability:

$E(W_t | W_T = y) = \frac{t}{T} y$, and $\text{Var}(W_t | W_T = y) = t - \frac{t^2}{T}$

Note: $W_t = \frac{t}{T}W_T + (W_t - \frac{t}{T}W_T)$

For $X_0 = a$ and $X_T = b$, $X_t = a + \frac{t}{T} (b-a) + B_t$

* Implementation:

$W_T = \sqrt{T} Z_0$, and $t_m = \frac{t_l+t_r}{2}$

$W_m = W_l + \alpha (W_r - W_l) + \beta Z_i$

$\alpha = \frac{t_m - t_l}{t_r - t_l}$

$\beta = \sqrt{\frac{(t_m-t_l)\times(t_r-t_m)}{t_r-t_l}}$
## Risk neutral measure
Given real world probability measure, $\mathcal{P}$ and money account $dB_t = rB_tdt$ ($B_t = e^{rt}$, $B_0 = 1$), a risk-neutral measure $\mathcal Q$ is a measure equivalent to $\mathcal P$ under which the discounted prices $X_t/B_t$ of the basic traded assets (dividends reinvested) are martingales.

By the Fundamental Theorem of Asset Pricing, such a $\mathcal Q$ exists if and only if the market admits no arbitrage, and it is unique if and only if the market is complete. Girsanov's theorem below constructs it for Black-Scholes.

Girsanov’s theorem: reweighting of every possible path using a positive martingale $\Lambda_t$ ($E^{\mathcal P}[\Lambda_T]=\Lambda_0 = 1$), defines an equivalent measure $\mathcal Q$ under which $W^{\mathcal Q}_t=W^{\mathcal P}_t+\int_0^t\lambda_s\,ds$ is a Brownian motion. It changes the drift of the stock price but leaves its volatility unchanged, because quadratic variation is the same under equivalent measures.

$\Lambda_T=\frac{d\mathcal Q}{d\mathcal P}$ is the Radon-Nikodym derivative. $\Lambda_t$ must be a true martingale ($E^{\mathcal P}[\Lambda_T]=1$); a sufficient condition is $E^{\mathcal P}\big[e^{\frac12\int_0^T\lambda_s^2ds}\big]<\infty$ (Novikov's condition).

For example, $f^\mathcal{P} (w) = \frac{1}{\sqrt{2\pi t}}e^{-\frac{w^2}{2t}}$, $\Lambda_t = e^{-\lambda w - \frac{1}{2}\lambda^2 t}$, and $f^{\mathcal{Q}}(w) = \Lambda_t f^{\mathcal{P}}(w) = \frac{1}{\sqrt{2\pi t}}e^{-\frac{(w+\lambda t)^2}{2t}}$. This is equivalent to $w^{\mathcal{Q}} = w^{\mathcal{P}} + \lambda t$.

In continuous time, $\lambda_t$, $\Lambda_t = \frac{d \mathcal{Q}}{d\mathcal{P}} \vert_{\mathcal{F}_t} = e^{-\int_0^t \lambda_sdW_s^{\mathcal{P}} - \frac{1}{2}\int_0^t \lambda_s^2ds}$ and $d\Lambda_t = - \lambda_t \Lambda_t dW^{\mathcal{P}}_t$.

$$
\begin{aligned}
\underset{A \in \mathcal{F}_T}{\mathcal{Q}(A)} 
& = E^{\mathcal{Q}}[1_A] = E^{\mathcal{P}}[1_A \Lambda_T]\\
E^{\mathcal{Q}}[X] 
&= E^{\mathcal{P}}[X\Lambda_T]
\end{aligned}
$$

If $W^{\mathcal{P}}_t$ is a Brownian motion under $\mathcal{P}$, then  $W^{\mathcal{Q}}_t= W^{\mathcal{P}}_t + \int_0^t \lambda _s ds$ ($dW^{\mathcal{Q}}_t = \lambda_tdt + dW^{\mathcal{P}}_t$) is a Brownian motion under $\mathcal{Q}$. 

$W^{\mathcal{Q}}_0 = 0$, $\langle W^{\mathcal{Q}}_t \rangle = \langle W^{\mathcal{P}}_t \rangle = t$, and $W^{\mathcal{Q}}$ is martingale under $\mathcal{Q}$ ($\Lambda_tW^{\mathcal{Q}}_t$ is martingale under $\mathcal{P}$ since $d(\Lambda_tW^{\mathcal{Q}}_t) = \Lambda_t(1-W^{\mathcal{Q}}_t\lambda_t)dW^{\mathcal{P}}_t$, then $E^{\mathcal{Q}}[W^{\mathcal{Q}}_t \vert \mathcal{F}_s] = \frac{E^{\mathcal{P}}[\Lambda_tW^{\mathcal{Q}}_t | \mathcal{F}_s]}{\Lambda_s} = W^{\mathcal{Q}}_s$)

Under $\mathcal{P}$: $dS_t = \mu S_tdt + \sigma S_t dW^{\mathcal{P}}_t$

Under $\mathcal{Q}$: $M_t = \frac{e^{qt}S_t}{B_t}$ is a martingale.

Under $\mathcal{P}$:

$$
\begin{aligned}
dM_t 
&= d(\frac{e^{qt}S_t}{B_t}) \\
&= e^{qt}\frac{dS_t}{B_t} - \frac{e^{qt}S_t}{B_t^2}dB_t +q \frac{e^{qt}S_t}{B_t} dt\\
& = M_t \Big ((\mu - r + q )dt + \sigma dW^{\mathcal{P}}_t \Big )\\
d\Lambda_t 
&= -\lambda \Lambda_tdW^{\mathcal{P}}_t \\
d(\Lambda_tM_t)
&= M_td\Lambda_t + \Lambda_t dM_t + d\Lambda_t \cdot dM_t\\
&= \Lambda_tM_t\Big ((\mu-r+q-\sigma \lambda)dt + (\sigma-\lambda) dW^{\mathcal{P}}_t \Big )
\end{aligned}
$$

Setting $dt$ term to 0, we have $\lambda = \frac{\mu-r+q}{\sigma}$, and $dW^{\mathcal{Q}}_t = \frac{\mu-r+q}{\sigma}dt + dW^{\mathcal{P}}_t$.

$$
\begin{aligned}
dS_t 
&= \mu S_t dt + \sigma S_t (dW^{\mathcal{Q}}_t - \frac{\mu-r+q}{\sigma}dt) \\
&= (r-q)S_tdt + \sigma S_t dW^{\mathcal{Q}}_t \\
dM_t 
&= \sigma M_t dW^{\mathcal{Q}}_t
\end{aligned}
$$

### Stock numéraire $\mathcal{Q}^S$

Under $\mathcal{Q}$, $M_t = \frac{e^{qt}S_t}{B_t}$ is a martingale. We can choose the numéraire as $e^{qt}S_T$

$\Lambda_t^S = \frac{d\mathcal{Q}^S}{d\mathcal{Q}} = \frac{S_t}{E^{\mathcal{Q}}[S_t]}$, $E^{\mathcal{Q}}[S_t] = B_tS_0e^{-qt}$. Then $\Lambda_t^S = \frac{e^{qt}S_t}{B_tS_0} = \frac{1}{S_0}M_t$ and $d\Lambda_t^S = \sigma \Lambda_t^S dW^{\mathcal{Q}}_t = -\lambda \Lambda_t^S dW^{\mathcal{Q}}_t$, where $\lambda = -\sigma$. Finally, $dW^{\mathcal{Q}^S}_t = -\sigma dt + dW^{\mathcal{Q}}_t$. 

$$
dS_t = (r - q + \sigma^2) S_t dt+\sigma S_t dW^{\mathcal{Q}^S}_t
$$

$\frac{B_t}{e^{qt}S_t}$ is a martingale under $\mathcal{Q}^S$, because $E^{\mathcal{Q}^S}[\frac{B_t}{e^{qt}S_t} \vert \mathcal{F}_s ] = \frac{E^{\mathcal{Q}}[\frac{B_t}{e^{qt}S_t}\Lambda_t^S \vert \mathcal{F}_s]}{\Lambda_s^S} = \frac{1/S_0}{\Lambda_s^S} = \frac{B_s}{e^{qs}S_s}$. 

**$\frac{\text{any asset (dividends reinvested)}}{\text{numéraire}}$ is a martingale under the measure whose numéraire is used.**

$$
\begin{aligned}
\frac{d\mathcal Q^N}{d\mathcal Q}\Big \vert_{\mathcal F_t}
&=\Lambda^N_t=\frac{N_t/B_t}{N_0/B_0} \\
E^{\mathcal Q^N}\Big[\frac{X_t}{N_t}\Big \vert \mathcal F_s\Big]
&=\frac{E^{\mathcal Q}\big[\frac{X_t}{N_t}\Lambda^N_t \mid \mathcal F_s\big]}{\Lambda^N_s} \\
&=\frac{\frac{B_0}{N_0}E^{\mathcal Q}\big[\frac{X_t}{B_t}\mid\mathcal F_s\big]}{\Lambda^N_s}=\frac{\frac{B_0}{N_0}\frac{X_s}{B_s}}{\frac{N_s/B_s}{N_0/B_0}}=\frac{X_s}{N_s}
\end{aligned}
$$

## Heston model
Heston is incomplete, the following derived under the risk-neutral measure $\mathcal{Q}$

$$
\begin{aligned}
dS_t 
&= (r-q)S_tdt + \sqrt{v_t}S_tdW_t^S \\
dX_t 
&= d\big(\text{ln}(S_t)\big) = (r-q-\frac{1}{2}v_t)dt + \sqrt{v_t}dW_t^S
\end{aligned}
$$

Quadratic variation: $\langle X \rangle_t = \lim\limits_{|P|\rightarrow 0} \sum_{k=1}^{n}(X_{t_k}-X_{t_{k-1}})^2 = \int_0^{t} v_s ds$, where $|P|=\max(t_k-t_{k-1})$ and $t_0=0,\dots,t_n=t$

$dv_t = \kappa(\theta-v_t)dt + \xi\sqrt{v_t}dW_t^v$

$dW^SdW^v = \rho dt$

$dW_t^S = \rho dW_t^v + \sqrt{1-\rho^2}dW_t^{\perp}$, with $W^{\perp}$ independent of $W^v$
* Parameters:
  - $\kappa$: mean reversion speed
  - $\theta$: long-run mean variance
  - $\xi$: volatility of volatility, (smile curvature)
  - $\rho$: correlation between $S_t$ and $v_t$ (skew)
* Feller condition: $2\kappa\theta \ge \xi^2$
* Implementation: two independent normal vectors ($Z_v$, $\epsilon_S$) and $Z_S = L\epsilon_S$ (L is the Cholesky decomposition of the correlation matrix among assets):
   $X = \text{ln}(S)$
  
   $dX = (r-q-\frac{1}{2}v)dt + \sqrt{v}dW^S$
  
  $dW^v = \frac{1}{\xi\sqrt{v}}(dv - \kappa(\theta-v)dt)$
  
  $dW^{\perp} = Z_S\sqrt{dt}$

$$
\begin{aligned}
dX &=  (r-q-\frac{1}{2}v)dt + \sqrt{v}(\rho dW^v + \sqrt{1-\rho^2}Z_S\sqrt{dt}) \\
&= (r-q-\frac{1}{2}v)dt + \frac{\rho}{\xi}\big(dv - \kappa(\theta-v)dt\big) +  \sqrt{1-\rho^2}Z_S\sqrt{vdt}
\end{aligned}
$$

, where $dv = v_{t+\Delta t} - v_{t}$, and $v = \bar{v} = \frac{1}{2}(v_{t+\Delta t}+v_t)$ (a trapezoid rule for $\int vdt$, so the scheme is approximately, not exactly, a martingale)
### Quadratic-Exponential (QE) Scheme (Andersen 2008)
#### Volatility moments:
$m = E[v] = \theta - (\theta - v_t) e^{-\kappa \Delta t}$, given $\frac{dm}{d\Delta t} = \kappa(\theta - m)$ 

$g = E[v^2]$ and $\frac{dg}{d\Delta t} + 2\kappa g = (2\kappa\theta+\xi^2)m$ 

$s^2 = \text{Var}[v] = E[v^2] - (E[v])^2 = g - m^2 = \frac{v_t \xi^2}{\kappa}e^{-\kappa \Delta t}(1-e^{-\kappa \Delta t}) + \frac{\theta \xi^2}{2\kappa}(1-e^{-\kappa\Delta t})^2$

#### Dispersion ratio: $\psi=\frac{s^2}{m^2}$
* $\psi \le \psi_c = 1.5$, high variance, $v(t+\Delta t) = a(b+Z_v)^2$, where $Z_v \sim N(0,1)$, scaled non-central $\chi^2$ distribution
  - $E[v] = a(b^2+1)$
  - $E[v^2] = a^2(b^4+6b^2+3)$
  - Solve for: $\psi b^4 + (2\psi-4) b^2 + \psi -2 = 0$, and $a = \frac{m}{b^2+1}$
  - $b^2 = \frac{2}{\psi}-1+\sqrt{\frac{2}{\psi}(\frac{2}{\psi}-1)}$
  - $\psi \le 2$ 
* $\psi \gt \psi_c = 1.5$, variance approaches zero, $f(v) = p\delta(v) + (1-p)\beta e^{-\beta v} I_{v > 0}$, Dirac $\delta$ mass $p$ and an exponential tail with rate $\beta$
  - $E[v] = \frac{1-p}{\beta}$
  - $E[v^2] = \frac{2(1-p)}{\beta^2}$
  - $\beta = \frac{2m}{m^2+s^2} = \frac{2}{m(1+\psi)}$, and $p = \frac{s^2-m^2}{m^2+s^2} = \frac{\psi-1}{\psi+1}$
  - $\psi > 1$
  - When $u = \frac{1}{2}\text{erfc}(\frac{-Z_v}{\sqrt{2}}) \sim \text{Uniform}(0,1)$:
    
$$
v = \begin{cases} 0, & \text{if } u \le p \\
\frac{1}{\beta}\text{ln}(\frac{1-p}{1-u}), & \text{if } u \gt p \end{cases}
$$
## Heston characteristic function
$f(X,v,t) = E[e^{iu\text{ln}(S_T)} \vert S_t, v_t] = E[e^{iuX_T} \vert X_t, v_t]$, under risk-neutral, $f$ is a martingale. $\tau = T - t$, then $f(X, v, \tau)$ satisfying PDE:

$$
\begin{aligned}
\frac{\partial f}{\partial \tau} 
&= (r-q-\frac{1}{2}v)\frac{\partial f}{\partial X} + \kappa(\theta - v)\frac{\partial f}{\partial v} \\
&+ \frac{1}{2}v \frac{\partial ^2 f}{\partial X^2} + \rho \xi v \frac{\partial^2 f}{\partial X \partial v} + \frac{1}{2}\xi ^ 2 v\frac{\partial ^2 f}{\partial v^2}
\end{aligned}
$$

Initial condition: $f(X, v, \tau=0) = e^{iuX}$

Guess an exponential-affine ansatz: $f(X, v, \tau) = e^{C(\tau, u) + D(\tau, u)v + iuX}$. Applying the initial condition, it gives us: $C(0, u) = 0$ and $D(0, u) = 0$.

$$
\begin{aligned}
\frac{\partial f}{\partial \tau} 
&= (\frac{\partial C}{\partial \tau} + v\frac{\partial D}{\partial \tau})f \\
\frac{\partial f}{\partial X}
&= iuf \quad \frac{\partial ^2 f}{\partial X^2} = -u^2f \\
\frac{\partial f}{\partial v}
&= Df \quad \frac{\partial ^2 f}{\partial v^2} = D^2f \quad \frac{\partial ^ 2 f}{\partial X \partial v} = iuDf
\end{aligned}
$$

$$
\begin{aligned}
\frac{\partial D}{\partial \tau} 
&= \frac{1}{2}\xi^2 D^2 - \underbrace{(\kappa - i\rho \xi u)}_{\beta} D +\underbrace{(-\frac{1}{2})(u^2+iu)}_{\alpha} \\
\frac{\partial C}{\partial \tau}
&= i(r-q)u+\kappa \theta D
\end{aligned}
$$

Solve for $D$: $\frac{\partial D}{\partial \tau} = \frac{1}{2}\xi^2D^2 - \beta D + \alpha$

$$
\begin{aligned}
\frac{1}{2}\xi^2 x^2 - \beta x + \alpha = 0 \\
x_{\pm} = \frac{\beta \pm d}{\xi^2}, \quad d = \sqrt{\beta^2-2\xi^2\alpha} \\
\frac{1}{d} \Big ( \text{ln}(\frac{D-x_+}{D-x_-}) - \text{ln}(\frac{x_+}{x_-}) \Big )= \tau \\ 
\frac{D-x_+}{{D-x_-}} 
= \frac{x_+}{x_-}e^{d\tau}, \quad \frac{1}{g} = \frac{x_+}{x_-}
\end{aligned}
$$

$$
\begin{aligned}
D(\tau, u)
&= x_{-}\frac{1-e^{-d \tau}}{1 - ge^{-d\tau}} \\
C(\tau, u)
&= i(r-q)u\tau + \int_0^{\tau} \kappa\theta D(\tilde \tau, u)d\tilde \tau
\\
&= i(r-q)u\tau + \kappa \theta x_{-}\Big ( \tau + \frac{g-1}{gd}\text{ln}(\frac{1-ge^{-d\tau}}{1-g}) \Big ) \\
&= i(r-q)u\tau + \frac{\kappa \theta}{\xi ^2}\Big ( (\beta-d)\tau - 2\text{ln}(\frac{1-ge^{-d\tau}}{1-g}) \Big )
\end{aligned}
$$

### Gil-Peláez theorem

European call option with maturity $T$ and strike $K$:

$$
\begin{aligned}
C(T, K) 
&= e^{-rT}E^{\mathcal Q}[(S_T - K) \cdot 1_{S_T > K}] \\
&= e^{-rT}E^{\mathcal Q}[ S_T \cdot 1_{S_T > K}] - K e^{-rT} \underbrace{E^{\mathcal Q}[1_{S_T > K}]}_{P_2} \\
&= S_0e^{-qT}\underbrace{E^{\mathcal Q^S}[ 1_{S_T > K}]}_{P_1} - K e^{-rT} P_2 \\
&= S_0e^{-qT} P_1 - K e^{-rT} P_2
\end{aligned}
$$

Define $x_T = \text{ln}(S_T)$ and $k = \text{ln}(K)$:

$$
\begin{aligned}
1_{S_T > K} &= 1_{x_T > k} = \frac{1}{2} + \frac{1}{2}\text{sgn}(x_T-k)
\end{aligned}
$$

Dirichlet integral:

$$
I = \int_0^{+\infty} \frac{\text{sin}(ux)}{u} du = \frac{\pi}{2}\text{sgn}(x)
$$

Note: 

$$
\begin{aligned}
\int_0^{+\infty} \frac{\text{sin}t}{t} \, dt 
&= \int_0^{+\infty}\int_0^{+\infty} e^{-st} \text{sin}t  \,ds \, dt \\
&= \int_0^{\infty} \int_0^{\infty} \frac{e^{-t(s-i)} - e^{-t(s+i)}}{2i} \, dt \,ds \\
&= \int_0^{\infty} \frac{1}{1+s^2} \,  ds = \frac{\pi}{2}
\end{aligned}
$$

Calculate $P_2$ first:

$$
\begin{aligned}
P_2 
&= E^{\mathcal Q}[1_{S_T > K}] = \frac{1}{2} + \frac{1}{\pi} E^{\mathcal Q}[\text{sgn}(x_T-k)] \\
&= \frac{1}{2} + \frac{1}{\pi} E^{\mathcal Q}[\int_0^{\infty}\frac{\text{sin}\big (u(x_T-k) \big)}{u} \, du] \\
&=\frac{1}{2} + \frac{1}{\pi} E^{\mathcal Q} [\int_0^{\infty} \text{Re}(\frac{e^{iu(x_T-k)}}{iu}) \, du] \\
&=\frac{1}{2} + \frac{1}{\pi} \int_0^{\infty} \text{Re}(\frac{e^{-iuk} E^{\mathcal Q} [e^{iux_T}] }{iu}) \, du
\end{aligned}
$$

Heston characteristic function, $\phi(u) 
= E^{\mathcal{Q}}[e^{iuX_T} \vert X_0, v_0] = f(X_0, v_0, \tau=T) = e^{C(T,u)+D(T,u)v_0+iuX_0}$

$$
\begin{aligned}
P_2
&= \frac{1}{2} + \frac{1}{\pi} \int_0^{\infty} \text{Re}(\frac{e^{-iuk} \phi(u)}{iu}) \, du
\end{aligned}
$$

For $P_1$:

$$
\begin{aligned}
\phi ^S (u) 
&= E^{\mathcal Q^S}[e^{iux_T}] \\
&= E^{\mathcal Q}[\frac{S_T}{E^{\mathcal Q}[S_T]}e^{iux_T}] = E^{\mathcal Q}[\frac{e^{x_T}}{E^{\mathcal Q}[e^{x_T}]}e^{iux_T}]\\
&= \frac{E^{\mathcal Q}[e^{ix_T(u-i)}]}{E^{\mathcal Q}[e^{i(-i)x_T}]} = \frac{\phi(u-i)}{\phi(-i)} \\
P_1
&= \frac{1}{2} + \frac{1}{\pi} \int_0^{\infty} \text{Re}(\frac{e^{-iuk} \, \phi(u-i)}{iu \, \phi(-i)}) \, du
\end{aligned}
$$

## Dupire local volatility

### Fokker-Planck equation: 
Probability density of a stochastic process, $p(t, X_t)$, where $dX_t = \mu(t, X_t) dt + \sigma(t, X_t) dW_t$, satisfies:

$$
\frac{\partial p}{\partial t} = -\frac{\partial}{\partial X}(\mu p) + \frac{1}{2}\frac{\partial^2}{\partial X^2}(\sigma^2p)
$$
### Breeden-Litzenberger link:
The discounted value ($T=0$) of a European call option with strike $K$ and maturity $T$: $C(T,K) = e^{-rT}\int_{K}^{+\infty}(S_T-K)p(T, S_T)dS_T$, where $dS_t = (r-q)S_tdt + \sigma(t, S_t) S_t dW_t$. Using Leibniz rule, we can get:

$$
\begin{aligned}
\frac{\partial C}{\partial K} &= -e^{-rT}\int_{K}^{+\infty}pdS_T \\
\frac{\partial^2 C}{\partial K^2} &= e^{-rT}p(T,K)
\end{aligned}
$$

### Dupire formula:

$$
\begin{aligned}
\frac{\partial C}{\partial T} &= -rC + e^{-rT}\int_{K}^{+\infty}(S_T-K)\frac{\partial p}{\partial T}dS_T \\
&= -qC - (r-q)K\frac{\partial C}{\partial K} + \frac{1}{2}\sigma^2(T, K)K^2 \frac{\partial^2 C}{\partial K^2} \\
\sigma^2(T,K) &= \frac{\frac{\partial C}{\partial T} + qC + (r-q)K\frac{\partial C}{\partial K}}{\frac{1}{2}K^2\frac{\partial^2 C}{\partial K^2}} \\
&= \sigma_{\text{dup}}^{2}(T,K)
\end{aligned}
$$

## Stochastic Local Volatility (SLV)
### SLV dynamics with leverage function $L(t, S_t)$
Under a risk-neutral measure:
$dS_t = (r-q) S_t dt + L(t, S_t)\sqrt{v_t}S_tdW_t^S$

$dv_t = \kappa(\theta - v_t)dt + \xi\sqrt{v_t} dW^v$ with $dW^S dW^v = \rho dt$
### Gyöngy's theorem (1986)
For a multidimensional Itô process $dX_t = \beta_t dt + \delta_t dW_t$, there exist deterministic coefficients: $\mu(t,x) = E(\beta_t|X_t =x)$ and $\sigma(t,x)\sigma^T(t,x) = E[\delta_t\delta^T_t|X_t =x]$ such that the process $dY_t = \mu(t,Y_t)dt + \sigma(t,Y_t)d\tilde{W}_t$ has the same one-dimensional marginal distribution as $X_t$.
### Variance matching

$$
\begin{aligned}
\sigma^2_{\text{dup}}(t,S)S^2 &= L(t,S)^2S^2E[v_t|S_t=S] \\
L(t,S) &= \sqrt{\frac{\sigma_{\text{dup}}^2(t,S)}{E[v_t|S_t=S]}} = \frac{\sigma_{\text{dup}}(t,S)}{\sqrt{E[v_t|S_t=S]}}
\end{aligned}
$$
## Greek Calculations
### Likelihood ratio method (LRM)
For an asset with prices across time steps, $S = (S_{t_0=0}, S_{t_1}, \cdots, S_{t_M=T})$, constant volatility, $\sigma$, and its joint probability density, $p_{\theta}(S)$ (smooth in $\theta$ with a common support), the payoff of a derivative, $Y = e^{-rT}f(S)$, can be written as

$$
\begin{aligned}
\frac{\partial}{\partial \theta}E[Y] &= \frac{\partial}{\partial \theta} \int e^{-rT}f(x)p_{\theta}(x) dx = \int e^{-rT}f(x) \frac{\partial}{\partial \theta} p_{\theta}(x) dx \\
&= \int e^{-rT}f(x) \frac{\partial \text{ln}\big (p_{\theta}(x) \big)}{\partial \theta} p_{\theta}(x) dx \\
&= E[YU_{\theta}]
\end{aligned}
$$

, where $U_{\theta}(S) = \frac{\partial \text{ln}\big (p_{\theta}(S) \big)}{\partial \theta}$ is the score function.

Multistep Markovian paths: $\text{ln}\big (p (S_{t_0}, S_{t_1}, \cdots, S_{t_M})\big) = \sum_{m=1}^{M} \text{ln}\big ( p(S_{t_m}\vert S_{t_{m-1}}) \big)$

For Delta ($\Delta$): $\frac{\partial\text{ln}\big ( p_{\Delta}(S_{t_m}\vert S_{t_{m-1}}) \big)}{\partial S_0} = 0$ when $m > 1$

Under risk-neutral, one asset with $S_T = S_0 e^{(\mu - \frac{1}{2}\sigma^2)T + \sigma \sqrt{T} Z}$, where $\mu = r-q$ and $Z = \frac{\text{ln}\frac{S_T}{S_0}-(\mu-\frac{1}{2}\sigma^2)T}{\sigma \sqrt{T}} = u(S_T, S_0) \sim N(0, 1)$

From $t$ to $t+\Delta t$, $p(S_{t+\Delta t} \vert S_t) = \frac{\partial u(S_{t+\Delta t}, S_t)}{\partial S_{t+\Delta t}}\frac{1}{\sqrt{2\pi}}e^{-\frac{u^2(S_{t+\Delta t}, S_t)}{2}} = \frac{1}{S_{t+\Delta t}\sigma \sqrt{\Delta t}} \frac{1}{\sqrt{2\pi}}e^{-\frac{u^2(S_{t+\Delta t}, S_t)}{2}}$, and $\text{ln}\big( p(S_{t+\Delta t} \vert S_t) \big) = \text{ln}(\frac{1}{\sigma}) - \frac{1}{2} u^2(S_{t+\Delta t}, S_t) + \text{const}$

One period example:

$$
\begin{aligned}
U_\Delta &= \frac{\partial \text{ln}\big( p(S_{T} \vert S_0) \big)}{\partial S_0} = -u(S_T, S_0)\frac{\partial u(S_T, S_0)}{\partial S_0} \\
&= \frac{Z}{S_0\sigma \sqrt{T}} \\
U_\mathcal{V} &= \frac{\partial \text{ln}\big( p(S_{T} \vert S_0) \big)}{\partial \sigma} = -\frac{1}{\sigma} - u(S_T, S_0)\frac{\partial u(S_T, S_0)}{\partial \sigma} \\
&= \frac{Z^2-1}{\sigma} - Z\sqrt{T}
\end{aligned}
$$

For multi-asset derivatives with $d$ assets and correlation of log returns $R = LL^{T}$: we define $Z = u = L\epsilon = L\frac{dW}{\sqrt{dt}} \sim N(0, R)$

$$
\begin{aligned}
S_{i, t+\Delta t} &= S_{i,t} e^{(\mu_i - \frac{1}{2}\sigma_i^2)\Delta t + \sigma_i \sqrt{\Delta t} Z_{i,t+\Delta t}} \\
u_{i,t+\Delta t} &= Z_{i,t+\Delta t} = \frac{\text{ln}\frac{S_{i,t+\Delta t}}{S_{i,t}}-(\mu_i-\frac{1}{2}\sigma_i^2)\Delta t}{\sigma_i \sqrt{\Delta t}} \\
\frac{\partial u_{i,t+\Delta t}}{\partial S_{i,t}} &= \frac{-1}{S_{i,t}\sigma_i \sqrt{\Delta t}} \\
\frac{\partial u_{i,t+\Delta t}}{\partial S_{i,t+\Delta t}} &= \frac{1}{S_{i,t+\Delta t}\sigma_i \sqrt{\Delta t}}
\end{aligned}
$$

$\frac{\partial u_i}{\partial S_j} = 0$ when $i \neq j$, therefore the Jacobian determinant of the transformation from $S$ to $u$ is $\mathcal{J} = \prod_{i=1}^d \frac{1}{S_{i, t+\Delta t}\sigma_i \sqrt{\Delta t}}$

$$
\begin{aligned}
p(S_{t+\Delta t} \vert S_{t}) &= \frac{1}{(\sqrt{2\pi})^{d}\sqrt{\lvert R \rvert}} \lvert \mathcal{J} \rvert e^{-\frac{1}{2}u^TR^{-1}u} \\
\text{ln}\big ( p(S_{t+\Delta t} \vert S_{t}) \big) &= \sum_{i=1}^d\text{ln}(\frac{1}{\sigma_i}) - \frac{1}{2}u^T R^{-1} u + \text{const}
\end{aligned}
$$

$$
\begin{aligned}
U_{\Delta_i} &= \frac{\partial \text{ln}(p)}{\partial S_{i,0}} = - (\frac{\partial u}{\partial S_{i,0}})^TR^{-1}u \\
R^{-1}u & = (LL^T)^{-1} L \epsilon = L^{-T}\epsilon \\
U_{\Delta_i}  &= \frac{(L^{-T}\epsilon)_i}{S_{i,0}\sigma_i \sqrt{\Delta t}} = \frac{(L^{-T}dW)_i}{S_{i,0}\sigma_i \Delta t}
\end{aligned}
$$

$$
\begin{aligned}
U_{\mathcal{V_i}} &= \frac{\partial \text{ln}(p)}{\partial \sigma_i} \\
& = -\frac{1}{\sigma_i} - (\frac{\partial u}{\partial \sigma_i})^TR^{-1}u \\
&= -\frac{1}{\sigma_i} - (-\frac{(L\epsilon)_i}{\sigma_i}+\sqrt{\Delta t}) (L^{-T}\epsilon)_i \\
& = \frac{(L\epsilon)_i(L^{-T}\epsilon)_i-1}{\sigma_i} - \sqrt{\Delta t}(L^{-T}\epsilon)_i \\
& = \frac{(LdW)_i(L^{-T}dW)_i-\Delta t}{\sigma_i \Delta t} - (L^{-T}dW)_i
\end{aligned}
$$

For multiple periods from $t_0$ to $t_M$ with equal interval $\Delta t$:

$$
\begin{aligned}
U_{\Delta_i}  &= \sum_{m=1}^{M} \frac{\partial \text{ln}(p_m)}{\partial S_{i,0}} \\
& = \frac{(L^{-T}dW_1)_i}{S_{i,0}\sigma_i \Delta t} \\
U_{\mathcal{V_i}} &= \sum_{m=1}^{M} \frac{\partial \text{ln}(p_m)}{\partial \sigma_i} \\
&= \sum_{m=1}^{M}  \frac{(LdW_m)_i(L^{-T}dW_m)_i-\Delta t}{\sigma_i \Delta t} - (L^{-T}dW_m)_i
\end{aligned}
$$

### Pathwise
For an asset with prices across time steps, $S = (S_{t_0=0}, S_{t_1}, \cdots, S_{t_M = T})$, the payoff of its derivative is $Y = e^{-rT}f(S)$, where $f$ must be continuous and piecewise differentiable in $S$:

$$
\begin{aligned}
\frac{\partial E[Y]}{\partial \theta} &= \frac{\partial E[e^{-rT}f(S)]}{\partial \theta} \\
&= E[e^{-rT}\frac{\partial f(S)}{\partial \theta}] = E[e^{-rT}\frac{\partial f(S)}{\partial S}\frac{d S}{d \theta}] \\
& = E[e^{-rT}\sum_{m=0}^{M} \frac{\partial f(S)}{\partial S_{t_m}}\frac{d S_{t_m}}{d \theta}]
\end{aligned}
$$

For multi asset derivatives with $d$ assets: $\frac{\partial E[Y]}{\partial \theta} = E[e^{-rT}\sum_{i=1}^{d}\sum_{m=0}^{M} \frac{\partial f(S)}{\partial S_{i, t_m}}\frac{d S_{i, t_m}}{d \theta}]$

Under risk-neutral and constant volatility $\sigma$, $S_{t_m} = S_{t_{m-1}} e^{(\mu-\frac{1}{2}\sigma^2)\Delta t + \sigma \sqrt{\Delta t}Z_{t_m}}$, and $\Delta t = t_m - t_{m-1}$:

$$
\begin{aligned}
\frac{\partial S_{t_m}}{\partial S_{t_{m-1}}} &= \frac{S_{t_m}}{S_{t_{m-1}}} \\
\frac{\partial S_{t_m}}{\partial \sigma} &= S_{t_m}(-\sigma \Delta t + \sqrt{\Delta t}Z_{t_m})
\end{aligned}
$$

We can calculate first $\frac{d S_{t_m}}{d S_0}$ and $\frac{d S_{t_m}}{d \sigma}$:

$$
\begin{aligned}
\frac{d S_{t_m}}{d S_0} &= \frac{\partial S_{t_m}}{\partial S_{t_{m-1}}}\frac{d S_{t_{m-1}}}{d S_0} + \frac{\partial S_{t_m}}{\partial S_0} \\
&= \frac{\partial S_{t_m}}{\partial S_{t_{m-1}}}\frac{\partial S_{t_{m-1}}}{\partial S_{t_{m-2}}} \cdots \frac{\partial S_{t_1}}{\partial S_{t_{0}}} \\
&= \frac{S_{t_m}}{S_{t_{m-1}}}\frac{S_{t_{m-1}}}{S_{t_{m-2}}} \cdots \frac{S_{t_1}}{S_{t_{0}}} = \frac{S_{t_m}}{S_0}
\end{aligned}
$$

, where $\frac{\partial S_{t_m}}{\partial S_0} = 0$  ($m>1$) and $\frac{\partial S_{t_1}}{\partial S_{t_0}} = \frac{S_{t_1}}{S_0}$.

$$
\begin{aligned}
\frac{d S_{t_m}}{d \sigma} &= \frac{\partial S_{t_m}}{\partial S_{t_{m-1}}}\frac{d S_{t_{m-1}}}{d \sigma} + \frac{\partial S_{t_m}}{\partial \sigma} \\
&= \frac{S_{t_m}}{S_{t_{m-1}}}\frac{d S_{t_{m-1}}}{d \sigma} + S_{t_m}(-\sigma \Delta t + \sqrt{\Delta t}Z_{t_m}) \\
&= \frac{S_{t_m}}{S_{t_{m-1}}} \big( \frac{d S_{t_{m-1}}}{d \sigma} + S_{t_{m-1}}(-\sigma \Delta t + \sqrt{\Delta t}Z_{t_m}) \big ) \\
&= \frac{S_{t_m}}{S_{t_{m-1}}} \big( \frac{d S_{t_{m-1}}}{d \sigma} + S_{t_{m-1}}(-\sigma \Delta t + dW_{t_m}) \big ) \\
&=\frac{S_{t_m}}{S_{t_{m-1}}}\Big(S_{t_{m-1}}(-\sigma t_{m-1}+W_{t_{m-1}})+S_{t_{m-1}}(-\sigma\Delta t+dW_{t_m})\Big) \\
& = S_{t_m}(-\sigma t_m+W_{t_m})
\end{aligned}
$$

, where assuming $\frac{dS_{t_{0}}}{d\sigma}=S_{t_{0}}(-\sigma t_{0}+W_{t_{0}}) = 0$ ($m=1$), $dW_{t_m} = \sqrt{\Delta t}Z_{t_m}$, and $W_{t_m} = W_{t_{m-1}}+dW_{t_m} = \sum_{k \le m}\sqrt{\Delta t}Z_{t_k}$

Then $\Delta$ and $\mathcal{V}$: 

$$
\begin{aligned}
\Delta_i
&= E[e^{-rT} \sum_{m=0}^{M} \frac{\partial f(S)}{\partial S_{i, t_m}}\frac{S_{i, t_m}}{S_{i,0}}] \\
\mathcal{V}_i
& = E[e^{-rT} \sum_{m=0}^{M} \frac{\partial f(S)}{\partial S_{i, t_m}}S_{i, t_m}(-\sigma_i t_m+W_{t_m})]
\end{aligned} 
$$

, where $\frac{dS_{j,t_m}}{d\sigma_i}=\delta_{ij}S_{i, t_m}(-\sigma_i t_m+W_{t_m})$.

## Crank-Nicolson PDE Solver

Payoff $V(S_t,t)$ satisfying the Black-Scholes PDE: $\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2S^2\frac{\partial ^2 V}{\partial S^2} + \mu S \frac{\partial V}{\partial S} - rV = 0$, where $\mu = r-q$.
Switching variable $\tau = T-t$, $V = V(S_{T-\tau}, T-\tau)$ and $\frac{\partial V}{\partial \tau} = \frac{1}{2}\sigma^2S^2\frac{\partial ^2 V}{\partial S^2} + \mu S \frac{\partial V}{\partial S} - rV = \mathcal{L}V$, where $\mathcal{L} = \frac{1}{2}\sigma^2S^2\frac{\partial ^2 }{\partial S^2} + \mu S \frac{\partial }{\partial S} - r$

To discretize in $x = \text{ln}(S)$, then:
$\mathcal{L}= \frac{1}{2}\sigma^2\frac{\partial ^2 }{\partial x^2} + (\mu-\frac{1}{2}\sigma^2) \frac{\partial }{\partial x} - r = \frac{1}{2}\sigma^2\frac{\partial ^2 }{\partial x^2} + \nu \frac{\partial }{\partial x} - r$, where $\nu = \mu-\frac{1}{2}\sigma^2$

From $\tau_{n}$ to $\tau_{n+1}$ and $\Delta \tau = \tau_{n+1}-\tau_n$ where $\tau_0 = 0,\tau_1, \dots, \tau_N = T$:

$$
\begin{aligned}
\frac{V^{n+1}-V^{n}}{\Delta \tau} = \frac{1}{2}(\mathcal{L}V^{n+1}+\mathcal{L}V^n) 
\end{aligned}
$$

Given a grid $x_0, x_1, \cdots, x_M$ and $\Delta x = x_i - x_{i-1}$ for $i=1,2,\cdots M$

$$
\begin{aligned}
\frac{\partial ^2 V_i}{\partial x^2} 
&\approx \frac{V_{i+1}-2V_i+V_{i-1}}{\Delta x^2} \\
\frac{\partial V_i}{\partial x}
&\approx \frac{V_{i+1}-V_{i-1}}{2\Delta x} \\
\mathcal{L}V_i
&\approx \big (\frac{1}{2}\frac{\sigma^2}{\Delta x^2} - \frac{\nu}{2\Delta x} \big ) V_{i-1} + \big (-\frac{\sigma^2}{\Delta x^2}-r \big) V_i + \big (\frac{1}{2}\frac{\sigma^2}{\Delta x^2} + \frac{\nu}{2\Delta x} \big) V_{i+1} \\
&=\alpha V_{i-1} + \beta V_i + \gamma V_{i+1}
\end{aligned}
$$

, where $\alpha = \frac{1}{2}\frac{\sigma^2}{\Delta x^2} - \frac{\nu}{2\Delta x}$, $\beta = -\frac{\sigma^2}{\Delta x^2}-r$, and $\gamma = \frac{1}{2}\frac{\sigma^2}{\Delta x^2} + \frac{\nu}{2\Delta x}$.

$$
\frac{V_i^{n+1}-V_i^{n}}{\Delta \tau} = \frac{1}{2}(\alpha V_{i-1}^n + \beta V_i^n + \gamma V_{i+1}^n) + \frac{1}{2}(\alpha V_{i-1}^{n+1} + \beta V_{i}^{n+1} + \gamma V_{i+1}^{n+1})
$$

$$
\begin{aligned}
-\frac{\Delta \tau}{2}\alpha V_{i-1}^{n+1} + (1-\frac{\Delta \tau}{2}\beta)V_i^{n+1} - \frac{\Delta \tau}{2}\gamma V_{i+1}^{n+1} &= \frac{\Delta \tau}{2}\alpha V_{i-1}^{n} + (1+\frac{\Delta \tau}{2}\beta)V_i^{n} + \frac{\Delta \tau}{2}\gamma V_{i+1}^{n} \\
a V_{i-1}^{n+1} + b V_i^{n+1} + c V_{i+1}^{n+1} &= d_i
\end{aligned}
$$

, where $a=-\frac{\Delta \tau}{2}\alpha$, $b=1-\frac{\Delta \tau}{2}\beta$, $c=-\frac{\Delta \tau}{2}\gamma$, and $d_i = \frac{\Delta \tau}{2}\alpha V_{i-1}^{n} + (1+\frac{\Delta \tau}{2}\beta)V_i^{n} + \frac{\Delta \tau}{2}\gamma V_{i+1}^{n}$

$$
\begin{pmatrix}
b & c & & & \\
a & b & c & & \\
& \ddots & \ddots & \ddots & \\
& & a & b & c \\
& & & a & b
\end{pmatrix}
\begin{pmatrix}V_1^{n+1} \\ V_2^{n+1} \\ \vdots \\ V_{M-2}^{n+1} \\ V_{M-1}^{n+1}\end{pmatrix} = \begin{pmatrix} d_1-aV_0^{n+1} \\ d_2  \\ \vdots \\ d_{M-2} \\ d_{M-1}-cV_M^{n+1} \end{pmatrix}
$$

, where $V_0^{n+1}$ and $V_M^{n+1}$ are boundaries evaluated at $x_0$ and $x_M$, respectively, at $\tau_{n+1}$
### Thomas scheme
$V_i$ denotes $V_i^{n+1}$, the unknown at the new time level.

Forward sweep: 
Define $\tilde d_1 = d_1-aV_0$, $\tilde d_{M-1} = d_{M-1}-cV_M$ and $\tilde d_i = d_i$ for $1<i<M-1$

$b_1^{\prime} = b,\quad d_1^{\prime} = \tilde d_1$

$b_i^{\prime} = b-\frac{a}{b_{i-1}^{\prime}}c, \quad d_i^{\prime} = \tilde d_i-\frac{a}{b_{i-1}^{\prime}}d_{i-1}^{\prime}$ for $i=2,\dots, M-1$

Backward sweep:

$V_{M-1} = \frac{d_{M-1}^{\prime}}{b_{M-1}^{\prime}}$

$V_{i} = \frac{d_{i}^{\prime}-cV_{i+1}}{b_{i}^{\prime}}$ for $i=M-2,\dots, 1$

### Boundary conditions
General case: payoffs $V_0^0$, and $V_M^0$ at $\tau=0$: $V_0^n=V_0^0e^{-r\tau_n}, V_M^n=V_M^0e^{-r\tau_n}$ for $n=1,\dots, N$

For a European call option, $V=\text{max}(e^x-K, 0)$ at $\tau = 0$, and $V_0^n = 0, \quad V_M^{n} = e^{x_M}e^{-q\tau_n}-Ke^{-r\tau_n}$

For a European put option, $V=\text{max}(K-e^x, 0)$ at $\tau = 0$, and $V_0^n=Ke^{-r\tau_n}-e^{x_0}e^{-q\tau_n}, V_M^n=0$
### Finding the value
Interpolate the $V^N$ ($\tau=T$) at initial spot $x(t=0)$ or $S(t=0)$, or find the $V^N$ at the grid spot equal to the initial spot

## Alternating Direction Implicit (ADI) 
### Two-asset PDE

$$
\begin{aligned}
\frac{\partial V}{\partial \tau}
&= \underbrace{\rho\sigma_1 \sigma_2  \frac{\partial^2 V}{\partial x_1 \partial x_2}}_{A_0 \text{(Mixed)}} \\
&+
\underbrace{\frac{1}{2} \sigma_1^2 \frac{\partial^2 V}{\partial x_1^2} + (r-q_1-\frac{\sigma_1^2}{2}) \frac{\partial V}{\partial x_1} - \frac{1}{2} r V}_{A_1 (\text{Asset 1})} \\
&+ \underbrace{\frac{1}{2} \sigma_2^2 \frac{\partial^2 V}{\partial x_2^2} + (r-q_2-\frac{\sigma_2^2}{2}) \frac{\partial V}{\partial x_2} - \frac{1}{2} r V}_{A_2 (\text{Asset 2})} \\
&= AV
\end{aligned}
$$

, where $A_{0,1,2}$ and $A=A_0+A_1+A_2$ are operators

$$
A_0V_{i,j}\approx\rho\sigma_1\sigma_2 \frac{V_{i+1,j+1}-V_{i+1,j-1}-V_{i-1,j+1}+V_{i-1,j-1}}{4 \Delta x_1\Delta x_2}
$$

### Douglas-Rachford step
Assume $V_n$ is known:

$$
\begin{aligned}
\frac{V_{n+1}-V_n}{\Delta \tau} 
&= AV_{n} \\
V_{n+1}-V_n
&= \Delta \tau AV_n
\end{aligned}
$$

$\theta$-scheme (a generalization):

$$
\begin{aligned}
\frac{V_{n+1}-V_n}{\Delta \tau} 
&= \theta AV_{n+1} + (1-\theta) AV_n \\
(I-\theta \Delta \tau A)(V_{n+1}-V_n) 
&= \Delta \tau A V_n \\
\Big(I-\theta \Delta \tau (A_0+A_1+A_2) \Big)(V_{n+1}-V_n)
&= \Delta \tau A V_n
\end{aligned}
$$

Since $A_0$ cannot be factored into tridiagonal matrices, drop $\theta \Delta \tau A_{0}$ from the left-hand side.

$$
\begin{aligned}
(I-\theta \Delta \tau A_1)(I-\theta \Delta \tau A_2) 
&= I - \theta \Delta \tau A_1 - \theta \Delta \tau A_2 + \mathcal{O}(\Delta \tau^2) \\
&\approx I - \theta \Delta \tau (A_1+A_2)
\end{aligned}
$$

$$
(I-\theta \Delta \tau A_1)(I-\theta \Delta \tau A_2) (V_{n+1}-V_n) = \Delta \tau A V_n
$$

1. Explicit $A$: $Y_0 = V_n + \Delta \tau A V_n$

$$
(I-\theta \Delta \tau A_1)(I-\theta \Delta \tau A_2) (V_{n+1}-V_n) = Y_0 - V_n
$$

2. Implicit $A_1$: $Y_1 - V_n = (I-\theta \Delta \tau A_2)(V_{n+1}-V_n)$

$$
\begin{aligned}
(I-\theta \Delta \tau A_1)(Y_1 - V_n) 
&= Y_0 - V_n \\
(I-\theta \Delta \tau A_1) Y_1
&= Y_0 - \theta \Delta \tau A_1 V_n
\end{aligned}
$$

3. Implicit $A_2$: $Y_2 = V_{n+1}$

$$
\begin{aligned} 
(I-\theta \Delta \tau A_2)(Y_2-V_n) 
&= Y_1 - V_n \\ 
(I-\theta \Delta \tau A_2) Y_2
&= Y_1 - \theta \Delta \tau A_2 V_n
\end{aligned}
$$

$(I-\theta \Delta \tau A_1)$ and $(I-\theta \Delta \tau A_2)$ are tridiagonal matrices and can be solved using Thomas scheme

### Hundsdorfer-Verwer (HV) scheme
Given $Y_0 - V_n = \Delta \tau A V_n$, and replacing $V_{n+1}$ on the LHS with $\tilde Y_0$ and $V_{n+1}$ on the RHS with $Y_2$:

$$
\begin{aligned}
V_{n+1}-V_n 
&= \frac{1}{2}\Delta \tau A V_n + \frac{1}{2}\Delta \tau A V_{n+1} \\
 &= (Y_0-V_n) + \frac{1}{2} \Delta \tau A(V_{n+1}-V_n)\\
 \tilde Y_0 
 &= Y_0 + \frac{1}{2}\Delta \tau A (Y_2 - V_n)
\end{aligned}
$$

Run two implicit Douglas-Rachford sweeps to stabilize $\tilde Y_0$ when $\Delta \tau$ is large and use $Y_2$ as the baseline state on the RHS, then $\tilde Y_2 = V_{n+1}$ can be solved as:

$$
\begin{aligned}
(I-\theta \Delta \tau A_1) \tilde Y_1  
&= \tilde Y_0 - \theta \Delta \tau A_1 Y_2 \\
(I-\theta \Delta \tau A_2) \tilde Y_2  
&= \tilde Y_1 - \theta \Delta \tau A_2 Y_2
\end{aligned}
$$

From $(I-\theta\Delta\tau A_1)(I-\theta\Delta\tau A_2)(V_{n+1}-Y_2)=\tilde Y_0-Y_2=\mathcal O(\Delta\tau^2)$ we get $V_{n+1}-Y_2=\mathcal O(\Delta\tau^2)$, so $V_{n+1}-\tilde Y_0=\theta\Delta\tau(A_1+A_2)(V_{n+1}-Y_2)+\dots=\mathcal O(\Delta\tau^3)$. Hence $V_{n+1}=\tilde Y_0+\mathcal O(\Delta\tau^3)=V_n+\Delta\tau AV_n+\tfrac12\Delta\tau^2A^2V_n+\mathcal O(\Delta\tau^3)$, which matches the Taylor expansion of the exact solution to second order. The local error is $\mathcal O(\Delta\tau^3)$ and the global error is $\mathcal O(\Delta\tau^2)$, for any $\theta$.

### Craig–Sneyd (CS) scheme

$$
\begin{aligned}
\tilde Y_0 
 &= Y_0 + \frac{1}{2}\Delta \tau A_0 (Y_2 - V_n) \\
(I-\theta \Delta \tau A_1) \tilde Y_1  
&= \tilde Y_0 - \theta \Delta \tau A_1 V_n \\
(I-\theta \Delta \tau A_2) \tilde Y_2  
&= \tilde Y_1 - \theta \Delta \tau A_2 V_n
\end{aligned}
$$

Only when $\theta = \frac{1}{2}$, error is at $\mathcal{O}(\Delta \tau^2)$
### Heston model
It can also be applied to solve Heston PDE.

$$
\begin{aligned}
\frac{\partial V}{\partial \tau}
&= \underbrace{\rho \xi v S\frac{\partial^2 V}{\partial S \partial v}}_{A_0 \text{(Mixed)}} \\
&+
\underbrace{\frac{1}{2} v S^2 \frac{\partial^2 V}{\partial S^2} + (r-q) S \frac{\partial V}{\partial S} - \frac{1}{2} r V}_{A_1 \text{ (Spot } S\text{)}} \\
&+ \underbrace{\frac{1}{2} \xi^2 v \frac{\partial^2 V}{\partial v^2} + \kappa(\theta-v) \frac{\partial V}{\partial v} - \frac{1}{2} r V}_{A_2 \text{ (Variance } v\text{)}}
\end{aligned}
$$

