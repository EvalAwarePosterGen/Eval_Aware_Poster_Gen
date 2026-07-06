Zirui Liu 1 Jiatong Li 1 Yan Zhuang 1 Qi Liu * 1 2 Shuanghong Shen 2 Jie Ouyang 1 Mingyue Cheng 1 Shijin Wang 1 3

1

## Abstract

Arena-based evaluation is a fundamental yet significant evaluation paradigm for modern AI models, especially large language models (LLMs). Existing framework based on ELO rating system suffers from the inevitable instability problem due to ranking inconsistency and the lack of attention to the varying abilities of annotators. In this paper, we introduce a novel stable arena framework to address these issues by enhancing the ELO Rating System. Specifically, we replace the iterative update method with a Maximum Likelihood Estimation (MLE) approach, m-ELO, and provide theoretical proof of the consistency and stability of the MLE approach for model ranking. Additionally, we proposed the am-ELO, which modify the Elo Rating's probability function to incorporate annotator abilities, enabling the simultaneous estimation of model scores and annotator reliability. Experiments demonstrate that this method ensures stability, proving that this framework offers a more robust, accurate, and stable evaluation method for LLMs.

## 1. Introduction

The rapid advancement of large language models (LLMs) (Jin et al., 2024b; Ouyang et al., 2025; Cheng et al., 2025) has led to the proliferation of "model arenas"—platforms designed to compare and evaluate multiple models, identifying their relative strengths and weaknesses (Chiang et al., 2024). These arenas play a critical role in driving innovation and shaping the deployment of cutting-edge LLMs across diverse applications. The ELO rating system (Elo, 1967), a well-established methodology for quantitatively

![](_page_0_Figure_8.jpeg)

Figure 1. An example of ELO score. The error bar represents the standard deviation and the error line represents the difference between the maximum or minimum value and the mean value. The line chart represents the ELO scores estimated from the records of the specific annotator.

assessing the relative capabilities of competitors in games, forms the theoretical foundation for the evaluation systems in most existing model arenas (Bai et al., 2022; Boubdir et al., 2023).

A significant issue with the current ELO method is its instability, which can be attributed to two main factors: 1) From an algorithmic perspective, *the existing ELO method treats the data as dynamic, making the results highly sensitive to the order in which the data is presented* (Aldous, 2017; Li et al., 2024; Zhang et al., 2024a). In other words, when the same records are shuffled and re-evaluated, the ELO method often yields inconsistent scores. For instance, as shown in Figure 1, the significant error (highlighted in gray) complicates the comparison of models with similar abilities. 2) The judgment of human annotators varies across different aspects such as quality, relevance, and importance of texts. For example, in the line chart in Figure 1, different annotators provide inconsistent ELO scores for each model. However, the arena-based evaluation paradigm, which involves human participation, *overlooks these individual differences among humans* (Welinder & Perona, 2010; Raykar & Yu, 2011).

Ignoring this variability introduces biases and instability into the evaluation process, further undermining the credibility of both the results and the decisions derived from

<sup>1</sup> State Key Laboratory of Cognitive Intelligence, University of Science and Technology of China, Hefei, China 2 Institute of Artificial Intelligence, Hefei Comprehensive National Science Center, Hefei, China 3 iFLYTEK Co., Ltd, Hefei, China. Correspondence to: Qi Liu <qiliuql@ustc.edu.cn>.

<sup><</sup>i>Proceedings of the 42 st *International Conference on Machine Learning*, Vancouver, Canada. PMLR 267, 2025. Copyright 2025 by the author(s).

![](_page_1_Figure_1.jpeg)

Figure 2. The traditional iterative ELO method and our proposed am-ELO method based on MLE.

them (Eickhoff, 2018). These instabilities diminish the interpretability and practical value of ELO scores, eroding confidence in the conclusions drawn from such evaluations, particularly when they are used to inform high-stakes decisions regarding model deployment or research directions.

In this work, we propose a novel stable arena framework to address these shortcomings. As illustrated in Figure 2, to mitigate the inconsistencies in ELO scores, we introduce a maximum likelihood estimation (MLE)-driven ELO rating method, referred to as m-ELO. By deriving the theoretical properties of this reformulation, we demonstrate that the proposed method produces consistent results without altering the fundamental principles of the original ELO method. Furthermore, to account for variability in annotator performance, we propose an annotator ability-aware enhancement method for ELO (am-ELO), grounded in psychometrics (Morizot et al., 2009; Furr, 2021). By modifying the ELO probability function, we estimate the annotator's ability and adjust their contribution accordingly, leading to a more accurate and equitable aggregation of evaluation results.

Through experiments on real-world datasets, we demonstrate that our framework effectively models annotators while ensuring the consistency of ELO scores. Furthermore, in simulation experiments, our method not only identifies anomalous annotators but also reduces the inconsistency of ELO scores to 30% compared to the traditional ELO method. This indicates that our approach effectively mitigates the instability inherent in the traditional ELO method.

## 2. Background and Related Work

Arena-based evaluation is an important subfield within the broader domain of LLM evaluation. Unlike traditional evaluation paradigms (Zellers et al., 2019; Hendrycks et al., 2020; Cobbe et al., 2021; Liang et al., 2022; Jin et al., 2024a), which typically assess a model's performance against predefined benchmarks, arena-based evaluation involves models

competing directly with others. Current research in this area can generally be divided into three key categories: Battle Scenarios, Annotators, and Ranking Systems.

Battle Scenario The classic battle scenario is exemplified by the Chatbot Arena (Chiang et al., 2024), in which models respond to the same question and annotators compare their outputs. However, this approach are susceptible to the inherent biases of the annotators. To address this issue, several studies have incorporated multiple models working collaboratively to generate and evaluate responses, enabling iterative improvements (Zhao et al., 2024). Notable examples of this approach include LLMChain (Bouchiha et al., 2024) and ChatEval (Chan et al., 2024). While such strategies offer increased fairness, they come with trade-offs, including higher computational costs and potential instability.

Annotator In arena-based evaluation, the comparison of results typically involves human annotators (Cheng et al., 2024) or highly capable LLMs, such as GPT-4 (Achiam et al., 2023) and Claude (Anthropic). Additionally, some researchers have explored the use of specialized referee models for this task, such as PandaLM (Wang et al., 2023), JudgeLM (Zhu et al., 2023), and Auto-J (Li et al., 2023), which are designed to enhance the evaluation process.

Ranking Systems for LLM Evaluation Ranking systems play a crucial role in arena-based LLM evaluation (Busa-Fekete et al., 2014; Szor¨ enyi et al. ´ , 2015; Chernoff, 1992). Among the existing approaches, many arena-based methods rely on the ELO Rating System to model LLMs' capabilities (Coulom, 2007; Pelanek ´ , 2016). The ELO rating system, grounded in the Bradley-Terry model (Hunter, 2004; Rao & Kupper, 1967), is widely used in competitive games (Sismanis, 2010; Ebtekar & Liu, 2021) to predict the likelihood of one competitor outperforming another based on their relative abilities. However, due to its dynamic nature, which is tailored for traditional competitive games, the ELO system introduces instability in LLM evaluation. To mitigate this instability, existing approaches typically perform multiple random shuffles of the annotated dataset and calculate ELO scores for each iteration (Sismanis, 2010). The statistical summary, such as the mean or variance of the scores across these shuffles, is then used as the final evaluation metric. Although this strategy provides a practical solution, it does not fundamentally resolve the inconsistency introduced by the sequential updates in the ELO method.

# 3. Preliminary

Arena-based Evaluation is a highly anticipated method in LLMs evaluation, where models are compared head-to-head on benchmarks or datasets and the results are annotated by evaluators. Let S = {(i, j, k, Wij )|i, j ∈ [N], k ∈ [M]} Algorithm 1 The Traditional ELO Rating System Input: Dataset S, Scaling Factor K, Init Score Rinit Initialize: Set of Scores RSi ← ∅, Score of Models Ri ← Rinit Calculate ELO Score: for (i, j, Wij ) ∈ S do R′ i ← Ri + K · (Wij − P(Ri , Rj )) R′ j ← Rj + K · (Wji − P(Rj , Ri)) end for Output: ELO Score (R1, · · · , RN ).

represent the comparative dataset we have collected, where N is the number of models and M is the number of annotators. Each element (i, j, k, Wij ) ∈ S indicates that model i and model j engaged in a battle, and annotator k provided the result Wij . Specifically, Wij = 1 indicates that model i won the battle, Wij = 0 indicates that model j won, and Wij = 0.5 indicates a tie. The goal of the arena-based evaluation is to estimate the ranking scores R = (R1, . . . , RN ) for the models based on the record S.

ELO Rating System The ELO rating system is a widely used method for ranking competitors based on pairwise comparisons. In the ELO system, each competitor (or model) is assigned a rating R, which represents its relative strength. When two models, i and j, compete, their respective ratings, Ri and Rj , are used to calculate the expected probability of each outcome: P(Ri , Rj ) = P(Wij = 1) = 1 1+e −C(Ri−Rj ) , where C is a constant that scales the difference in ratings. After observing the actual outcome of the match, the ratings are updated as follows:

$$R_{i}^{\prime}=R_{i}+K\cdot(W_{ij}-P(R_{i},R_{j})),\tag{1}$$ $$R_{j}^{\prime}=R_{j}+K\cdot(W_{ji}-P(R_{j},R_{i})),$$

where K is a scaling factor that controls the magnitude of rating changes. The pseudo-code for this process is shown in Algorithm 1. However, the existing ELO method is iterative and highly sensitive to the order of the data. This is irrational for LLMs' evaluation because evaluation can be seen as a static process (Zhan et al., 2024). Specifically, the errors introduced by the ELO method arise from the algorithm's dynamics rather than the data itself, which undermines the statistical significance of the ELO scores for many models.

Moreover, current algorithms do not account for differences in annotator abilities. They treat all annotators as if they have the same ability C, mixing annotation records randomly. This assumption can introduce bias and instability into the evaluation process.

## 4. Better Performance estimation with ELO

Earlier, we introduced the traditional ELO method and highlighted its key challenges, including ranking inconsistencies and the lack of consideration for annotator variability. To address these issues, this section presents a stable arena framework with improvements to the ELO method.

#### 4.1. MLE for ELO (m-ELO) Estimation

The traditional ELO rating estimation method is based on an iterative algorithm, and the results are highly dependent on the order of the samples. This explains why ELO ratings often lack consistency. Inspired by the insensitivity of maximum likelihood estimation (MLE) to the sample order, we propose an MLE-driven ELO estimation algorithm, termed m-ELO. Specifically, for the record dataset S, its log-likelihood function can be expressed as follows:

$$\ln L=\sum_{(i,j,W_{ij})\in S}W_{ij}\ln P(R_{i},R_{j})+W_{ji}\ln P(R_{j},R_{i}),\tag{2}$$

where P(Ri , Rj ) = 1 1+e −C(Ri−Rj ) . The result of the MLE method, (R∗ 1 , R∗ 2 , . . . , R∗ N ), can be obtained by solving the extreme point of the log-likelihood function using gradient descent. Specifically, for any given model n ∈ [N], the gradient of the log-likelihood function with respect to its rating Rn is:

$$\frac{\partial\ln L}{\partial R_{n}}=\sum_{(n,j,W_{nj})\in S}C(W_{nj}-P(R_{n},R_{j})),\tag{3}$$

By comparing Equations 1 and 3, we observe that the two formulas share a consistent structure. This highlights the essence of the ELO algorithm: it performs gradient descent with a learning rate of K C on the MLE for each annotated sample. Gradient descent based on individual samples rarely converges, which reveals a key shortcoming of the traditional ELO method.

Convergence Analysis Although the estimation results of the MLE method are not influenced by the sample order, another important consideration is whether the log-likelihood function has only one extreme point. If multiple extreme points exist, it could still lead to inconsistencies in the ELO rankings. Unfortunately, because ELO scores are relative, it is clear that if (R∗ 1 , R∗ 2 , . . . , R∗ N ) is an extreme point, then (R∗ 1 + ϵ, R∗ 2 + ϵ, · · · , R∗ N + ϵ) is also an extreme point. Thus, the extreme points of the log-likelihood function are not unique. However, when we fix the score of one of the models, we obtain the following theorem (Zermelo, 1929):

Theorem 4.1. *Assume* R0 = 0 and |S| *is sufficiently large, then the log-likelihood function* lnL *with respect* to (R2, · · · , RN ) *is a concave function and has at most one extreme point.*

Drawing from Theorem 4.1, we can assert that the ELO score obtained through the MLE method is relatively stable between models, meaning that the difference in ability between any two models remains stable.

Replacing the iterative method with the MLE approach makes the ELO method more flexible. Additionally, it allows us to model annotator abilities during the evaluation process. In the next section, we will adopt ideas from psychometrics to propose a feasible modeling approach and analyze its interpretability.

#### 4.2. Annotator Modeling m-ELO (am-ELO) Estimation

Although ability modeling is not commonly seen in LLM evaluation, many ability modeling methods have been developed in education and psychometrics (Liu et al., 2021; Wang et al., 2022; Zhang et al., 2024b; Zhuang et al., 2022; Liu et al., 2024). One prominent method is Item Response Theory (IRT) (Embretson & Reise, 2013; Zhu et al., 2022; Nguyen & Zhang, 2022; Polo et al., 2024). IRT posits that an examinee's performance on a test depends solely on its ability θ and the properties of the questions. The standard model is the two-parameter logistic (2PL) model, defined as: Pj (θ) = P(yj = 1) = 1 1+e −aj (θ−bj ) , where yj = 1 indicates a correct response to question j, and aj and bj ∈ R represent the discrimination and difficulty of question j.

As noted, the parameter a in IRT can be interpreted as the discrimination parameter. Similarly, in the ELO method, the fixed value C can also be understood as the discrimination parameter. To account for annotator variability, we replace the fixed value C in the probability density estimation with a parameter θk that is specific to annotator k:

$$P(R_{i},R_{j}|\theta_{k})=\frac{1}{1+e^{-\theta_{k}(R_{i}-R_{j})}},\tag{4}$$

This new formulation has the following properties:

- Maintain symmetry: The symmetry to the model's abilities Ri and Rj is preserved even after modifying the constant C to an annotator-related parameter θk, such that P(Ri , Rj |θk) + P(Rj , Ri |θk) = 1
- Discriminative ability (θk > 0): When the abilities of two models are identical, the change in win probability caused by small variations in ability values is positively correlated with annotator's ability θk = 4 ∂P (Ri,r) ∂Ri Ri=r . Therefore, the annotator's ability θk represents the maximum discriminative ability.
- Anomalous annotator (θk < 0): When the discriminative ability θk, it is observed that for any model i with greater ability than model j, annotator k perceives the probability of model i winning as less than 0.5. This indicates that it is an anomalous annotator.

To estimate the parameters of the probability function, we consider its logarithmic likelihood function similarly:

$$\sum_{(i,j,k,W_{ij})\in S}W_{ij}\ln P(R_{i},R_{j}|\theta_{k})+W_{ji}\ln P(R_{j},R_{i}|\theta_{k}).\tag{5}$$

After modifying the probability function, we need to account for both the ELO scores of the models R = (R1, . . . , RN ) and the abilities of the annotators Θ = (θ1, . . . , θM) during gradient descent. For a model n ∈ [N] and annotator m ∈ [M], the gradients of lnL to them can be expressed as:

$$\frac{\partial\ln L}{\partial R_{n}}=\sum_{(x,j,k,W_{nj})\in S}\theta_{k}(W_{nj}-P(R_{n},R_{j}|\theta_{k})),$$ $$\frac{\partial\ln L}{\partial\theta_{m}}=\sum_{(i,j,m,W_{ij})\in S}(R_{i}-R_{j})(W_{ij}-P(R_{i},R_{j}|\theta_{m})).\tag{6}$$

This method allows us to simultaneously estimate the annotators' abilities during the MLE process. Beyond the concept of discrimination introduced by the improved probability function, we should also explore the practical significance of this ability estimation in the context of the arena. Through analysis, we find that the estimated annotator ability θk exhibits the following two properties:

Theorem 4.2. *Given that* θ *represents the ability of annotators estimated by am-ELO, the following conclusions can be drawn:*

*(1) If two annotators label the same set of samples* Wij , W′ ij *with abilities* θ1 and θ2 (θ2 > θ1)*, then:*

$$\sum_{(i,j,W_{i j})\in S^{\prime}}(R_{i}-R_{j})W_{i j}<\sum_{(i,j,W_{i j}^{\prime})\in S^{\prime}}(R_{i}-R_{j})W_{i j}^{\prime}.$$

*(2) If* θk < 0*, for each positive sample* (i, j, k, 1) *of annotator* k*, its loss* ∂ ln l ∂Ri < 0*, and for each negative sample* (i, j, k, 0) *of annotator* k, ∂ ln l ∂Ri > 0.

From Theorem 4.2, it is evident that the annotator abilities derived from MLE have practical significance. Specifically, P (i,j,Wij )∈S (Ri−Rj )Wij can be interpreted as the correlation between the annotations Wij and the rankings Ri − Rj . Theorem 4.2 (1) implies that a higher annotator ability corresponds to a greater value of P (i,j,Wij )∈S′ (Ri − Rj )Wij , meaning that *a larger* θk *indicates that the annotations from annotator* k *are more consistent with the overall rankings*. Meanwhile, Theorem 4.2 (2) suggests that an annotator with negative ability might annotate inconsistently or arbitrarily, and am-ELO can identify these anomalous annotators.

Normalization Although this method has strong interpretability for modeling annotators, it is not difficult to observe that, for such an optimization problem, if (R∗ 1 , · · · , R∗ N , θ∗ 1 , · · · , θ∗ M) is an extreme point, then

#### Algorithm 2 The am-ELO Rating System

Input: Dataset S, Learning Rate α, Epoch Epoch Initialize: Score of Models R and annotators' ability Θ for t = 1 to Epoch do Calculate MLE: lnL ← MLE(R, Θ, S) Optimize: R ← R + α ∂ ln L ∂R , Θ ← Θ + α ∂ ln L ∂Θ Normalization: Θ ← Θ 1 T ·Θ end for Output: ELO Score and annotators' ability (R, Θ).

#### Algorithm 3 The Stable Arena framework

Input: Learning Rate α, Epoch Epoch, Ability Threshold ϵ.

Initialize: Dataset S ← ∅, Data quantity threshold δ. while True do

S ← S ∪ Snew for k = 1 to M do δk = |{(i, j, x, Wij )|x = k}| end for S ′ ← {(i, j, k, Wij )|δk > δ} (R, Θ) ← am-ELO(S ′ , α, Epoch) (R1, · · · , RN ) = R Output: ELO Score (R1, · · · , RN ) (θ1, · · · , θN ) = Θ Filter annotators: S ← {(i, j, k, Wij )|θk > ϵ} end while

(αR∗ 1 , · · · , αR∗ N , 1 α θ ∗ 1 , · · · , 1 α θ ∗ M) is also an extreme point. Thus, when α < 0, the model score ranking will be completely reversed, leading to potential instability. To mitigate this issue, we impose a constraint on the annotator's ability:

$\theta_{1}+\theta_{2}+\cdots+\theta_{M}=1$.

From Theorem 4.2 (2), we know that θk > 0 corresponds to users who annotate normally. The significance of this normalization operation is essentially based on the assumption that the majority of annotators in the group are labeling responsibly (Nowak & Ruger ¨ , 2010). Based on this assumption, we determine whether the model rankings should follow the original order or be reversed.

#### 4.3. Stable Arena Framework

Algorithm 2 presents the pseudo-code for the am-ELO algorithm. The am-ELO algorithm performs gradient descent (Ruder, 2016) on the negative log-likelihood function over the entire dataset to find the extreme point, ultimately returning both the model scores and annotator abilities. Specifically, when considering only the m-ELO algorithm, the concavity of its log-likelihood function enables the use of Newton's method (Galantai ´ , 2000; Kelley, 2003) during optimization. This allows for dynamic adjustment of the learning rate, thereby improving convergence efficiency.

Building on the improvements to the ELO method discussed earlier, we introduce the Stable Arena Framework, a novel paradigm for arena-based evaluation, as detailed in Algorithm 3. To ensure more robust evaluations, we carefully screen the annotated data both before and after applying the am-ELO method. Specifically, upon incorporating new annotation samples, we first filter out annotators who have fewer than δ annotation records. This is crucial because annotators with fewer records tend to produce less reliable results. However, this does not imply permanent exclusion; once such annotators accumulate a sufficient number of annotations, their records will be reconsidered.

After evaluating both models and annotators, we further refine the process by filtering annotators based on their estimated abilities. Annotators with negative ability values, or those with ability values below a threshold ϵ, are deemed detrimental to the evaluation process. For these annotators, we either issue warnings or exclude them entirely from further evaluations. Moreover, since a higher θ indicates greater consistency between the annotations and the overall ranking, the LLM evaluation platform can reward annotators proportionally to their demonstrated abilities.

## 5. Experiments

In this section, we introduce and compare the performance of our proposed method with the traditional ELO method in predicting annotation results, highlighting the superior modeling capability of am-ELO. Additionally, we demonstrate the limitations of the traditional ELO method through a comparison of model rankings produced by various ELO methods and a case study. Next, we validate the convergence of the ELO rankings generated by our method, further reinforcing the validity of our approach for evaluating LLMs. Finally, to assess the stability of the ELO method, we apply four different strategies to perturb the annotators. Our results show that our method not only maintains stability in the tests but also effectively identifies anomalous annotators, emphasizing the superiority of our approach.

### 5.1. Dataset

We conduct experiments on a real annotation dataset, Chatbot (Zheng et al., 2023), which was collected from 13,000 distinct IP addresses in the Chatbot Arena between April and June 2023. The dataset consists of 33,000 curated conversations with pairwise human preferences. Each entry includes a question ID, the names of two models, their full conversation transcripts, the annotator's vote, and its ID. Due to the requirement for MLE in this experiment, individual samples may introduce instability. Consequently, we excluded annotator samples with fewer than 50 annotated records. The statistical information of the filtered dataset is shown in Table 1.

![](_page_5_Figure_1.jpeg)

Figure 3. The result of each LLMs on different evaluation method. Specifically, the line chart represents the normalized ELO scores↑ (ranging from 0 to 1) of each LLM under different evaluation methods. The bar chart represents the Loss↓ (log-likelihood function) of each LLM's match records under different evaluation methods.

| Table 1. Statistics of the dataset |  |
| --- | --- |
| Dataset | Chatbot |
| #Annotators | 42 |
| #Models | 20 |
| #Response logs | 4321 |
| #Response logs per annotator | 102.88 |
| #Response logs per model | 216.05 |
| #Response logs per model pair | 22.74 |

#### 5.2. Setting

In this experiment, we consider a baseline model, the traditional ELO method, alongside two methods we proposed: m-ELO and am-ELO. For the iterative ELO method, we perform repeated experiments by shuffling the dataset 1000 times and averaging the results. The MLE is solved using the gradient descent (GD) approach with a learning rate of 0.1 and a fixed number of 2000 iterations. The code can be found in the github: https://github.com/ bigdata-ustc/am-ELO.

#### 5.3. Result and Case Study

The bar chart in Figure 3 presents the mean log-likelihood loss for each method. As shown, the loss difference between m-ELO and ELO, which share the same probability function, is minimal, while the loss for am-ELO is significantly lower than the other two methods. This indicates that am-ELO demonstrates better fitting ability. Furthermore, as shown in Table 2, am-ELO significantly outperforms the other two baseline models in prediction tasks, suggesting that am-ELO exhibits superior generalization ability. This

6

| Table 2. The Performance of ELO method for prediction. |
| --- |

| Method ELO | MSE↓ 0.1238± 0.0031 |  |  | AUC↑ 0.7492± 0.0068 |  |
| --- | --- | --- | --- | --- | --- |
| m-ELO am-ELO | 0.1234± 0.0029 0.1208± 0.0034 |  |  | 0.7503± 0.0066 0.7581± 0.0067 |  |
| Better | 0 207 148 |  |  | 28 | 0 |
| koala-13b | 46 | 0 | 10 | 5 | 147 |
| vicuna-7b | 46 | 9 | 0 | 2 | 66 |
| gpt-13b | 11 | 0 | 0 | 0 | 13 |
| Worse | 0 | 60 | 42 | 11 | 0 |

Figure 4. The heatmap shows the number of victories in battles between various models (Three models with similar abilities, koala-13b, vicuna-7b, gpt-13b, and the better or worse models than them). Each number in the figure represents the times the row model wins the column model in the battle.

also demonstrates that the improved probability function effectively models the annotators.

Meanwhile, the line chart in Figure 3 illustrates the ELO scores obtained from the three ELO methods. It is clear that the ranking trends of our proposed methods align closely with the traditional ELO method. However, there are some differences in the rankings of specific models, such as koala-13b, vicuna-7b, and gpt-13b.

To analyze these models with similar abilities, we categorize

![](_page_6_Figure_1.jpeg)

Figure 5. The Loss and Consistency of the evaluation method at each epoch on the Chatbot dataset.

the remaining models into two groups based on their ELO scores: "Better" and "Worse", representing models that are better or worse than the aforementioned models. We visualize the number of matches between these models. As shown in Figure 4, each number represents the number of times the model in the row defeated the model in the column. For example, the first row and third column indicate that vicuna-7b lost to "Better" models 148 times. From this, we observe that although the head-to-head records between koala-13b and vicuna-7b do not differentiate their abilities, both models defeated the same number of "Better" models. Meanwhile, vicuna-7b lost to fewer "Better" and "Worse" models. Based on this result, we conclude that vicuna-7b is stronger than koala-13b, which aligns with the rankings provided by both am-ELO and m-ELO.

However, due to Koala-13B's large number of victories over "Worse" models, the traditional ELO method disproportionately weighs these victories during the scoring process, ultimately ranking Koala-13B higher than Vicuna-7B. This issue suggests that avoiding strong opponents and repeatedly defeating weaker ones could artificially inflate a model's ranking, which is an undesirable outcome.

#### 5.4. The Convergence and Efficiency of ELO Methods

In this subsection, we discuss the convergence and efficiency of the proposed am-ELO. Our comparison methods not only three mentioned model but also am-ELO (w/o Norm), where normalization is not performed during training. To analyze the convergence and efficiency of the results obtained by each evaluation method, we record the loss (Loss) during the gradient descent process. Additionally, we perform five random initializations of the model parameters and calculate the consistency of the rankings (Consistency) (Hastie & Tibshirani, 1997) of the ELO scores output by these five models at each epoch. It should be noted that the iterative process of the traditional ELO method differs from the gradient descent approach of MLE. Therefore, we directly record the final output loss and consistency for the traditional ELO method. The results are shown in Figure 5.

As observed from the loss, the three MLE-based methods

all converge to a local minimum within a limited number of iterations. The loss at convergence for m-ELO is nearly identical to that of the traditional ELO, which is expected since both methods share the same probability estimation function. This once again demonstrates that m-ELO and traditional ELO are essentially equivalent. Moreover, am-ELO (w/o Norm) converges the fastest, followed by am-ELO, with m-ELO being the slowest. This is because am-ELO has more adjustable parameters compared to m-ELO, and am-ELO (w/o Norm) benefits from fewer constraints during the gradient descent process. However, as seen from the consistency, am-ELO (w/o Norm) quickly converges to different local minima, and its consistency stabilizes at 0.4. This suggests that the five outputs of this method exhibit two ordered sequences and three reversed sequences ( C 2 2+C 2 3 C2 5 = 0.4). On the other hand, am-ELO not only achieves stable rankings after sufficient gradient descent iterations but does so more efficiently than m-ELO. This demonstrates that the proposed am-ELO method strikes a balance between convergence and efficiency.

#### 5.5. The Stability of Various ELO Methods

Since directly verifying the stability of the am-ELO method during the evaluation process is challenging, we use simulation experiments to introduce perturbation to the annotators. Specifically, we perturb the annotators' results using four strategies to simulate the presence of anomalous annotators that may occur during testing:

- Random: If model A wins, the result will have a 50% chance of being changed to "Tie" and a 50% chance of being changed to "model B wins", vice versa.
- Equal: All results are changed to "Tie".
- Flip: If model A wins, the result will be flipped to "model B wins", and vice versa. The outcome "Tie" remains unchanged.
- Mixed: A random selection is made from the first three perturbation strategies for each instance.

These perturbations mimic scenarios where intentional mislabeling occurs in annotations. Considering that the majority of annotators in the arena will annotate normally, the number of perturbations in our simulation experiment will not exceed half of the total number of annotators. We expect a stable scoring method to have two key properties: (1) it should produce ELO rankings consistent with those without perturbations, and (2) it should identify the anomalous annotators. The ground truth for the consistency of the ELO score is the pairwise comparison between the ELO rankings with and without perturbations, and the ground truth for identifying anomalous annotators is the F1-score

![](_page_7_Figure_1.jpeg)

Figure 6. This figure contains four line charts and four scatter plots, corresponding to the ELO score consistency under the four types of perturbation, as well as the changes in annotator abilities obtained from am-ELO as the level of perturbation increases.

![](_page_7_Figure_3.jpeg)

Figure 7. The line chart of F1-score for outlier detection at different thresholds under the four types of perturbation.

(Chen & Lin, 2006) of the annotators' abilities obtained from am-ELO. A higher F1-score indicates better accuracy in detecting the perturbations.

The line charts in Figure 6 show the relationship between the ratio of perturbations and the consistency of ELO scores. We observe that am-ELO maintains higher consistency across various types of perturbations. Specifically, aside from the fact that the "Equal" perturbation itself is unlikely to affect rankings, leading to high consistency across all ELO methods, in the other three perturbation scenarios, am-ELO reduces the inconsistency rate to 30% compared to m-ELO or traditional ELO. Meanwhile, the scatter plot at the bottom of Figure 6 shows the changes in annotator abilities under each perturbation. Red dots represent annotators who were normal, while green dots represent those who were anomalous. It is clear that nearly all anomalous annotators

have ability scores below 0, indicating they are identified as noise points. Additionally, Figure 7 presents the F1 scores for detecting perturbations under thresholds of 0 and 0.005. Under different perturbations, the recognition accuracy reached 90% when ϵ = 0, and even up to 95% when ϵ = 0.005. These results demonstrate that our method effectively detects perturbations, models the annotators, and maintains the consistency of results, thereby alleviating the problem of ELO inconsistency.

## 6. Conclusion

In this study, we explored the instability of the ELO method in the context of LLM evaluation, emphasizing its impact on the reliability of evaluation outcomes. To address this issue, we introduced the Stable Arena Framework, which utilizes the MLE approach for ELO rating estimation and incorporates annotator ability parameters into the probability function. Our experiments demonstrated that am-ELO not only achieves more stable convergence but also effectively identifies anomalous annotators, resulting in rankings that are more aligned with human intuition. These findings suggest that our approach can significantly reduce the instability of ELO, enhancing the credibility and robustness of LLM evaluation, while providing a more stable and easily implementable framework for arena-based evaluation.

However, our method has certain limitations. Specifically, the dimensions of annotator modeling are somewhat simplistic, as it primarily captures the annotator's discriminatory ability and consistency with other annotators. This makes it challenging to fully capture the annotator's broader capabilities. In future work, we aim to refine the design of annotator ability dimensions to better leverage crowdsourcing for arena-based evaluation.

## Acknowledgements

This research was supported by grants from the National Key Research and Development Program of China (Grant No. 2024YFC3308200), the National Natural Science Foundation of China (62337001), the Key Technologies R & D Program of Anhui Province (No. 202423k09020039), China Postdoctoral Science Foundation (Grant No. 2024M760725) and the Fundamental Research Funds for the Central Universities.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

- Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.
- Aldous, D. Elo ratings and the sports model: A neglected topic in applied probability? 2017.
- Anthropic, S. Model card addendum: Claude 3.5 haiku and upgraded claude 3.5 sonnet. URL https: //api.semanticscholar.org/CorpusID: 273639283.
- Bai, Y., Jones, A., Ndousse, K., Askell, A., Chen, A., Das-Sarma, N., Drain, D., Fort, S., Ganguli, D., Henighan, T., et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. *arXiv preprint arXiv:2204.05862*, 2022.
- Boubdir, M., Kim, E., Ermis, B., Hooker, S., and Fadaee, M. Elo uncovered: Robustness and best practices in language model evaluation. *arXiv preprint arXiv:2311.17295*, 2023.
- Bouchiha, M. A., Telnoff, Q., Bakkali, S., Champagnat, R., Rabah, M., Coustaty, M., and Ghamri-Doudane, Y. Llmchain: Blockchain-based reputation system for sharing and evaluating large language models. In *2024 IEEE 48th Annual Computers, Software, and Applications Conference (COMPSAC)*, pp. 439–448, 2024. doi: 10.1109/COMPSAC61105.2024.00067.
- Boyd, S. and Vandenberghe, L. *Convex optimization*. Cambridge university press, 2004.
- Busa-Fekete, R., Hullermeier, E., and Sz ¨ or¨ enyi, B. ´ Preference-based rank elicitation using statistical mod-

els: The case of mallows. In *International conference on machine learning*, pp. 1071–1079. PMLR, 2014.

- Chan, C., Chen, W., Su, Y., Yu, J., Xue, W., Zhang, S., Fu, J., and Liu, Z. Chateval: Towards better llm-based evaluators through multi-agent debate. In *The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024*. OpenReview.net, 2024. URL https://openreview.net/ forum?id=FQepisCUWu.
- Chen, Y.-W. and Lin, C.-J. Combining svms with various feature selection strategies. *Feature extraction: foundations and applications*, pp. 315–324, 2006.
- Cheng, M., Zhang, H., Yang, J., Liu, Q., Li, L., Huang, X., Song, L., Li, Z., Huang, Z., and Chen, E. Towards personalized evaluation of large language models with an anonymous crowd-sourcing platform. In *Companion Proceedings of the ACM Web Conference 2024*, pp. 1035– 1038, 2024.
- Cheng, M., Luo, Y., Ouyang, J., Liu, Q., Liu, H., Li, L., Yu, S., Zhang, B., Cao, J., Ma, J., et al. A survey on knowledge-oriented retrieval-augmented generation. *arXiv preprint arXiv:2503.10677*, 2025.
- Chernoff, H. *Sequential design of experiments*. Springer, 1992.
- Chiang, W., Zheng, L., Sheng, Y., Angelopoulos, A. N., Li, T., Li, D., Zhu, B., Zhang, H., Jordan, M. I., Gonzalez, J. E., and Stoica, I. Chatbot arena: An open platform for evaluating llms by human preference. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*. OpenReview.net, 2024. URL https://openreview.net/forum? id=3MW8GKNyzI.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.
- Coulom, R. Computing "elo ratings" of move patterns in the game of go. *ICGA journal*, 30(4):198–208, 2007.
- Ebtekar, A. and Liu, P. An elo-like system for massive multiplayer competitions. *arXiv preprint arXiv:2101.00400*, 2021.
- Eickhoff, C. Cognitive biases in crowdsourcing. In *Proceedings of the eleventh ACM international conference on web search and data mining*, pp. 162–170, 2018.
- Elo, A. E. The proposed uscf rating system, its development, theory, and applications. *Chess life*, 22(8):242–247, 1967.
- Embretson, S. E. and Reise, S. P. *Item response theory*. Psychology Press, 2013.
- Furr, R. M. *Psychometrics: an introduction*. SAGE publications, 2021.
- Galantai, A. The theory of newton's method. ´ *Journal of Computational and Applied Mathematics*, 124(1-2):25– 44, 2000.
- Hastie, T. and Tibshirani, R. Classification by pairwise coupling. *Advances in neural information processing systems*, 10, 1997.
- Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring massive multitask language understanding. *arXiv preprint arXiv:2009.03300*, 2020.
- Hunter, D. R. Mm algorithms for generalized bradley-terry models. *The annals of statistics*, 32(1):384–406, 2004.
- Jin, Y., Choi, M., Verma, G., Wang, J., and Kumar, S. Mmsoc: Benchmarking multimodal large language models in social media platforms. In ACL, 2024a.
- Jin, Y., Zhao, Q., Wang, Y., Chen, H., Zhu, K., Xiao, Y., and Wang, J. Agentreview: Exploring peer review dynamics with llm agents. In *EMNLP*, 2024b.
- Johnson, C. R. Positive definite matrices. *The American Mathematical Monthly*, 77(3):259–264, 1970.
- Kelley, C. T. *Solving nonlinear equations with Newton's method*. SIAM, 2003.
- Li, C., Shi, L., Zhou, C., Huan, Z., Tang, C., Zhang, X., Wang, X., Zhou, J., and Liu, S. A merge sort based ranking system for the evaluation of large language models. In Bifet, A., Krilavicius, T., Miliou, I., and Nowaczyk, ˇ S. (eds.), *Machine Learning and Knowledge Discovery in Databases. Applied Data Science Track*, pp. 240–255, Cham, 2024. Springer Nature Switzerland. ISBN 978-3- 031-70378-2.
- Li, J., Sun, S., Yuan, W., Fan, R.-Z., Zhao, H., and Liu, P. Generative judge for evaluating alignment. *arXiv preprint arXiv:2310.05470*, 2023.
- Liang, P., Bommasani, R., Lee, T., Tsipras, D., Soylu, D., Yasunaga, M., Zhang, Y., Narayanan, D., Wu, Y., Kumar, A., et al. Holistic evaluation of language models. *arXiv preprint arXiv:2211.09110*, 2022.
- Liu, Q., Huang, Z., Yin, Y., Chen, E., Xiong, H., Su, Y., and Hu, G. Ekt: Exercise-aware knowledge tracing for student performance prediction. *IEEE Transactions on Knowledge and Data Engineering*, 33(1):100–115, 2021.
- Liu, Z., Yan, Z., Liu, Q., Li, J., Zhang, Y., Huang, Z., Wu, J., and Wang, S. Computerized adaptive testing via collaborative ranking. In *Neural Information Processing Systems*, 2024. URL https://api.semanticscholar. org/CorpusID:276259892.
- Morizot, J., Ainsworth, A. T., and Reise, S. P. Toward modern psychometrics. *Handbook of research methods in personality psychology*, 407, 2009.
- Nguyen, D. and Zhang, A. Y. A spectral approach to item response theory. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), *Advances in Neural Information Processing Systems*, volume 35, pp. 38818–38830. Curran Associates, Inc., 2022.
- Nowak, S. and Ruger, S. How reliable are annotations via ¨ crowdsourcing: a study about inter-annotator agreement for multi-label image annotation. In *Proceedings of the international conference on Multimedia information retrieval*, pp. 557–566, 2010.
- Ouyang, J., Pan, T., Cheng, M., Yan, R., Luo, Y., Lin, J., and Liu, Q. Hoh: A dynamic benchmark for evaluating the impact of outdated information on retrieval-augmented generation, 2025. URL https://arxiv.org/abs/ 2503.04800.
- O'Meara, O. T. *Introduction to quadratic forms*, volume 117. Springer, 2013.
- Pelanek, R. Applications of the elo rating system in adaptive ´ educational systems. *Computers & Education*, 98:169– 179, 2016.
- Polo, F. M., Weber, L., Choshen, L., Sun, Y., Xu, G., and Yurochkin, M. tinybenchmarks: evaluating llms with fewer examples. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*. OpenReview.net, 2024. URL https:// openreview.net/forum?id=qAml3FpfhG.
- Rao, P. and Kupper, L. L. Ties in paired-comparison experiments: A generalization of the bradley-terry model. *Journal of the American Statistical Association*, 62(317): 194–204, 1967.
- Raykar, V. C. and Yu, S. Ranking annotators for crowdsourced labeling tasks. *Advances in neural information processing systems*, 24, 2011.
- Ruder, S. An overview of gradient descent optimization algorithms. *ArXiv*, abs/1609.04747, 2016. URL https://api.semanticscholar.org/ CorpusID:17485266.
- Shi-gu, J. Application of lagrange mean value theorem. 2014. URL https://api.semanticscholar. org/CorpusID:124971556.
- Sismanis, Y. How i won the" chess ratings-elo vs the rest of the world" competition. *arXiv preprint arXiv:1012.4571*, 2010.
- Szor¨ enyi, B., Busa-Fekete, R., Paul, A., and H ´ ullermeier, E. ¨ Online rank elicitation for plackett-luce: A dueling bandits approach. *Advances in neural information processing systems*, 28, 2015.
- Thacker, W. C. The role of the hessian matrix in fitting models to measurements. *Journal of Geophysical Research: Oceans*, 94(C5):6177–6196, 1989.
- Wang, F., Liu, Q., Chen, E., Huang, Z., Yin, Y., Wang, S., and Su, Y. Neuralcd: a general framework for cognitive diagnosis. *IEEE Transactions on Knowledge and Data Engineering*, 2022.
- Wang, Y., Yu, Z., Zeng, Z., Yang, L., Wang, C., Chen, H., Jiang, C., Xie, R., Wang, J., Xie, X., et al. Pandalm: An automatic evaluation benchmark for llm instruction tuning optimization. *arXiv preprint arXiv:2306.05087*, 2023.
- Welinder, P. and Perona, P. Online crowdsourcing: rating annotators and obtaining cost-effective labels. In *2010 IEEE Computer Society Conference on Computer Vision and Pattern Recognition-Workshops*, pp. 25–32. IEEE, 2010.
- Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. Hellaswag: Can a machine really finish your sentence? *arXiv preprint arXiv:1905.07830*, 2019.
- Zermelo, E. Die berechnung der turnier-ergebnisse als ein maximumproblem der wahrscheinlichkeitsrechnung. *Mathematische Zeitschrift*, 29(1):436–460, 1929.
- Zhan, J., Wang, L., Gao, W., Li, H., Wang, C., Huang, Y., Li, Y., Yang, Z., Kang, G., Luo, C., et al. Evaluatology: The science and engineering of evaluation. *BenchCouncil Transactions on Benchmarks, Standards and Evaluations*, 4(1):100162, 2024.
- Zhang, Y., Zhang, M., Yuan, H., Liu, S., Shi, Y., Gui, T., Zhang, Q., and Huang, X. Llmeval: A preliminary study on how to evaluate large language models. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 38, pp. 19615–19622, 2024a.
- Zhang, Z., Wu, L., Liu, Q., Liu, J.-Y., Huang, Z., Yin, Y., Yan, Z., Gao, W., and Chen, E. Understanding and improving fairness in cognitive diagnosis. *Sci. China Inf. Sci.*, 67, 2024b. URL https: //api.semanticscholar.org/CorpusID: 269473652.
- Zhao, Q., Wang, J., Zhang, Y., Jin, Y., Zhu, K., Chen, H., and Xie, X. Competeai: Understanding the competition behaviors in large language model-based agents. In *ICML*, 2024.
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. Judging llm-as-a-judge with mt-bench and chatbot arena, 2023.
- Zhu, L., Wang, X., and Wang, X. Judgelm: Fine-tuned large language models are scalable judges. *arXiv preprint arXiv:2310.17631*, 2023.
- Zhu, Z., Arthur, D., and Chang, H.-H. A new person-fit method based on machine learning in cdm in education. *British Journal of Mathematical and Statistical Psychol*ogy, 75(3):616–637, 2022.
- Zhuang, Y., Liu, Q., Huang, Z., Li, Z., Shen, S., and Ma, H. Fully adaptive framework: Neural computerized adaptive testing for online education. In *Proceedings of the AAAI conference on artificial intelligence*, volume 36, pp. 4734– 4742, 2022.

## A. Proofs of Theorem 4.1

*Proof.* Assume R1 = 0 and consider the remaining variables (R2, · · · , RN ). For each sample (i, j, Wij ), consider the log-likelihood function ln l for this sample is given by:

$$\ln l=W_{i j}\ln P(R_{i},R_{j})+W_{j i}\ln P(R_{j},R_{i}).$$

The second-order partial derivatives of ln l are:

$$\begin{array}{l}{{\frac{\partial^{2}\ln l}{\partial R_{i}^{2}}=-C^{2}P(R_{i},R_{j})(1-P(R_{i},R_{j})),i\neq1,}}\\ {{\frac{\partial^{2}\ln l}{\partial R_{i}\partial R_{j}}=C^{2}P(R_{i},R_{j})(1-P(R_{i},R_{j})),i,j\neq1,}}\end{array}$$

Now, let the number of matches between model i and model j be δij and define aij = δijC 2P(Ri , Rj )(1 − P(Ri , Rj )). For the Hessian matrix (Thacker, 1989) of the log-likelihood function ∂ 2 ln L ∂R∂RT , its quadratic form (O'Meara, 2013) can be expressed as:

$$\mathbf{x}{\frac{\partial^{2}\ln L}{\partial\mathbf{R}\partial\mathbf{R}^{T}}}\mathbf{x}^{T}=-\sum_{i=2}^{N}\sum_{j=2}^{N}a_{i j}(x_{i}-x_{j})^{2}-\sum_{i=2}^{N}a_{i1}x_{i}^{2}-\sum_{j=2}^{N}a_{1j}x_{j}^{2}.$$

Note that aij ≥ 0, therefore:

$$\mathbf{x}{\frac{\partial^{2}\ln L}{\partial\mathbf{R}\partial\mathbf{R}^{T}}}\mathbf{x}^{T}\leq0.$$

The equality holds if and only if xi = xj = 0, i.e. x = 0. Since the quadratic form is strictly negative for all non-zero vectors x, the Hessian matrix ∂ 2 ln L ∂R∂RT is negative definite (Johnson, 1970). This implies that the log-likelihood function lnL is concave. Therefore, lnL can have at most one extreme point (Boyd & Vandenberghe, 2004), ensuring the uniqueness of the maximum likelihood solution.

## B. Proofs of Theorem 4.2

*Proof.* (1) For annotators 1 and 2, the following formula can be obtained from Equation 6:

$$\frac{\partial\ln L}{\partial\theta_{1}}=\sum_{(i,j,W_{ij})\in S^{\prime}}(R_{i}-R_{j})(W_{ij}-P(R_{i},R_{j}|\theta_{1}))\,,$$ $$\frac{\partial\ln L}{\partial\theta_{2}}=\sum_{(i,j,W^{\prime}_{ij})\in S^{\prime}}(R_{i}-R_{j})(W^{\prime}_{ij}-P(R_{i},R_{j}|\theta_{2}))\,,$$

Since ∂ ln L ∂θ1 = ∂ ln L ∂θ2 = 0, the difference between the two equations can be obtained:

$$\sum_{(i,j,W_{ij})\in S^{\prime}}(R_{i}-R_{j})(W_{ij}-W_{ij}^{\prime})=\sum_{(i,j,W_{ij})\in S^{\prime}}(R_{i}-R_{j})(P(R_{i},R_{j}|\theta_{1})-P(R_{i},R_{j}|\theta_{2}))$$

According to the Lagrange mean value theorem (Shi-gu, 2014), the following derivation can be derived:

$$=\sum_{(i,j,W_{i j}^{\prime})\in S^{\prime}}(R_{i}-R_{j})^{2}P_{i j}(\xi_{i j})(1-P_{i j}(\xi_{i j}))(\theta_{1}-\theta_{2})$$

Due to Pij (ξij )(1 − Pij (ξij )) > 0 and θ1 < θ2:

$$\sum_{(i,j,W_{i j})\in S^{\prime}}(R_{i}-R_{j})(W_{i j}-W_{i j}^{\prime})<0$$

(2) Because of 0 < P(Ri , Rj |θk) < 1 and θk < 0, for each positive sample (i, j, k, 1) of annotator k, we have ∂ ln l ∂Ri = θk(1 − P(Ri , Rj |θk)) < 0. Similarly, for each negative sample (i, j, k, 0) of annotator k, we have ∂ ln l ∂Ri = θk(0 − P(Ri , Rj |θk)) > 0.

