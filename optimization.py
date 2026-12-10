import pandas as pd
import numpy as np
from scipy.optimize import linprog

def optimize_distribution(data,cost_multiplier=1.0):
    latest=data.sort_values("year").groupby("region").tail(1)
    agg=latest.groupby("region").agg(production=("production_tons","mean"),
        demand=("demand_tons","mean"),storage=("storage_capacity_tons","mean"),
        unit_cost=("transport_cost_per_ton","mean")).reset_index()
    agg["surplus"]=np.maximum(0,agg.production-agg.demand)
    agg["deficit"]=np.maximum(0,agg.demand-agg.production)
    suppliers=agg[agg.surplus>0].reset_index(drop=True)
    receivers=agg[agg.deficit>0].reset_index(drop=True)
    if suppliers.empty or receivers.empty:
        return {"shipments":pd.DataFrame(columns=["from_region","to_region","tons","transport_cost"]),
                "total_cost":0.0,"demand_served":0.0,"unmet_demand":float(agg.deficit.sum())}
    n,m=len(suppliers),len(receivers)
    c=np.array([float(suppliers.loc[i,"unit_cost"]+receivers.loc[j,"unit_cost"])*cost_multiplier
                for i in range(n) for j in range(m)])
    # supply constraints and receiver demand constraints
    A_ub=[]; b_ub=[]
    for i in range(n):
        row=np.zeros(n*m); row[i*m:(i+1)*m]=1
        A_ub.append(row); b_ub.append(min(suppliers.loc[i,"surplus"],suppliers.loc[i,"storage"]))
    for j in range(m):
        row=np.zeros(n*m)
        for i in range(n): row[i*m+j]=1
        A_ub.append(row); b_ub.append(receivers.loc[j,"deficit"])
    res=linprog(c,A_ub=np.array(A_ub),b_ub=np.array(b_ub),bounds=(0,None),method="highs")
    records=[]
    if res.success:
        for i in range(n):
            for j in range(m):
                qty=res.x[i*m+j]
                if qty>1e-6:
                    records.append({"from_region":suppliers.loc[i,"region"],"to_region":receivers.loc[j,"region"],
                        "tons":qty,"transport_cost":qty*c[i*m+j]})
    ships=pd.DataFrame(records,columns=["from_region","to_region","tons","transport_cost"])
    served=float(ships.tons.sum()) if not ships.empty else 0.0
    return {"shipments":ships,"total_cost":float(ships.transport_cost.sum()) if not ships.empty else 0.0,
            "demand_served":served,"unmet_demand":max(0.0,float(agg.deficit.sum())-served)}
