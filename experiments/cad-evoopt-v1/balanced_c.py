"""Development-only Stage C ablation. The deployed Search.tune is unchanged."""
import hashlib

from evo_geometry import dimensions, prescribe


def tune(search,row,first,sil_floor):
    original=first['code']
    prefix=search.preamble+'\n\n' if search.preamble else ''
    helper=len(prefix.splitlines()) if original.startswith(prefix) else 0
    params=dimensions(original,helper)
    current=first
    values={}
    trials=[]
    base=[p[1] for p in params]
    gains=[0.]*len(params)
    seen={tuple(round(v,8) for v in base)}

    def probe(index,value):
        nonlocal current,values
        if len(trials)>=32: return
        proposed={**values,index:value}
        point=tuple(round(proposed.get(i,v),8) for i,v in enumerate(base))
        if point in seen: return
        seen.add(point)
        code=prescribe(original,proposed,helper)
        adjusted=search.inspect(row,{**first,'code':code},allow_finish=False)
        accepted=(adjusted['valid_single'] and adjusted['judge_score']>current['judge_score']+.002
                  and adjusted['sil']>=max(sil_floor,first['sil']-.015,current['sil']-.015))
        trials.append(dict(parameter=params[index][2],value=value,judge_score=adjusted['judge_score'],
                           sil=adjusted.get('sil'),accepted=accepted,valid_single=adjusted['valid_single'],
                           code_sha256=hashlib.sha256(code.encode()).hexdigest()))
        if accepted:
            gains[index]+=adjusted['judge_score']-current['judge_score']
            current,values=adjusted,proposed

    def pair(index,width):
        center=values.get(index,base[index])
        for direction in (-1,1):
            probe(index,center*(1+width*direction))

    for i,v in enumerate(base[:3]):
        for factor in (.75,.85,.92,1.08,1.18,1.30):
            probe(i,v*factor)
    for i in range(3,len(base)):
        pair(i,.10)
    # Give the remaining fine probes to dimensions with the largest accepted gains.
    ranked=sorted(range(len(base)),key=lambda i:-gains[i])
    for i in ranked:
        pair(i,.04)
    for i in ranked:
        if i<3: pair(i,.10)

    current={**current,'operations':first.get('operations',[])+[
        {'parameter':params[k][2],'old':params[k][1],'new':v} for k,v in sorted(values.items())]}
    return current,trials
