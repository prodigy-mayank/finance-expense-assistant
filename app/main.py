from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.schemas import Expense, Batch
from app.models import Models
from app.retrieval import PolicyStore
from app.workflow import Workflow

def create_app():
    @asynccontextmanager
    async def lifespan(app):
        store=PolicyStore()
        app.state.workflow=Workflow(Models(),store)
        yield
        store.close()
    api=FastAPI(title='Expense Review Assistant',version='0.1.0',lifespan=lifespan,
       description='Local portfolio prototype. Synthetic anomaly baseline; demo policy. Not fraud adjudication.')
    @api.get('/health')
    def health():return {'status':'ok','model_loaded':True}
    @api.post('/analyze')
    def analyze(expense: Expense):return api.state.workflow.run(expense)
    @api.post('/batch')
    def batch(batch: Batch):
        return {'results':[api.state.workflow.run(e) for e in batch.transactions]}
    return api
app=create_app()
