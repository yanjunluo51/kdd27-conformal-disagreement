# Verbatim elicitation prompts

The placeholders below were populated with the pseudonymized item descriptions
constructed from industry, total assets, return on assets, and leverage.
Temperature was set to zero.

## Firm absolute scoring

System:

> 你是中国能源/工业企业投资分析师。

User:

> 企业:{firm_description}  
> 背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下大型排放企业有减排责任。  
> 请给【该企业现在投资CCUS碳捕集的优先级】打分(0=最不该,10=最该)。只输出JSON{"score":0到10整数}

## Firm pairwise comparison

System:

> 你是中国能源/工业企业投资分析师。

User:

> 两家企业:  
> A={firm_A_description}  
> B={firm_B_description}  
> 背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下大型排放企业有减排责任。  
> 哪家【更该优先】投资CCUS碳捕集?只输出JSON{"winner":"A"或"B"}

Every unordered pair was presented in both orders. A win entered the ranking
only when the two presentations selected the same underlying firm.
