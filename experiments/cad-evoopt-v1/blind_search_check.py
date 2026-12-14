"""CPU-only integration fixture. Explicitly outside the evaluation runs; no vLLM requests."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import evo_search as e


def main():
    os.umask(0o077)
    run=e.HOME/'runs/cad_evoopt_v1/preflight_blind_fixture'
    options=SimpleNamespace(run=run,model='qwen4-35b')
    search=e.Search(options,[.35,.25,.25,.15])
    code='import cadquery as cq\nresult = cq.Workplane("XY").box(12, 17, 22)'
    shape=e.execute(code,search.render_cache)
    row={'id':'synthetic_box','images':shape['images']}
    count=[]
    def fixture(row,key,images,prompt,temp):
        rec=dict(code=code,source_response='synthetic:'+key,finish_reason='stop',
                 completion_tokens=20,prompt_tokens=30,truncated=False)
        if key=='a3':
            rec['code']=code.replace('.box(12, 17, 22)', '.rect(12, 17).extrude(22)')
        if key=='a5':
            rec['code']=code+'.edges().fillet(500)'
        count.append(key)
        return rec
    search.call=fixture
    results=[search.initial(row,k) for k in range(6)]
    a=e.seal_case(search,'A',row,results)
    assert a['valid_single'] and a['total_prompt_tokens']==6*30 and a['total_completion_tokens']==6*20
    aw=e.read(a['case_file'])
    assert len(aw['branches'])==2 and aw['branches'][0]['structure']!=aw['branches'][1]['structure']
    assert results[5]['operations']==[{'omitted_failed_finish':'fillet'}]
    b=e.seal_case(search,'B',row)
    assert b['llm_calls']==10 and b['total_prompt_tokens']==10*30 and b['total_completion_tokens']==10*20
    assert b['judge_score']==a['judge_score']
    c=e.seal_case(search,'C',row)
    cache=e.read(c['case_file'])
    assert 0<len(cache['parameter_trials'])<=32 and c['llm_calls']==b['llm_calls']
    assert c['judge_score']>=b['judge_score']
    assert set(e.pick([{'valid_single':False}]))==set()
    assert e.seal_case(search,'C',row)['code']==c['code']
    report={'fixture':'synthetic_box_cpu_only','distinct_A_branches':len(aw['branches']),
            'A_tokens':a['total_completion_tokens'],'B_tokens':b['total_completion_tokens'],
            'C_tokens':c['total_completion_tokens'],'C_evaluations':len(cache['parameter_trials']),
            'fillet_rule':results[5]['operations'][0],'resume':True,'GPU_inference':False,
            'case_measured_IoU':None}
    e.save(run/'checks.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
