from brewery_ai.agent.tools.base import ToolContext
from brewery_ai.agent.tools.publish import _stage_chain
from brewery_ai.jobs.manager import JobManager


def test_stage_chain_survives_a_cycle(project, fake_ui):  
    project.state.jobs.append({'job_id': 'a', 'init_from': 'b'})  
    project.state.jobs.append({'job_id': 'b', 'init_from': 'a'})  
    project.save()  
    ctx = ToolContext(project=project, ui=fake_ui, settings=None, backend=None, jobs=JobManager(project))  
    chain = _stage_chain(ctx, 'a')  
    assert [j['job_id'] for j in chain] == ['b', 'a']  
