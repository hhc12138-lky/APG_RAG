from flashrag.evaluator import Evaluator
from flashrag.dataset.utils import split_dataset, merge_dataset
from flashrag.utils import get_retriever, get_generator, get_refiner, get_judger
from flashrag.prompt import PromptTemplate


class BasicPipeline:
    """Base object of all pipelines. A pipeline includes the overall process of RAG.
    If you want to implement a pipeline, you should inherit this class.
    """

    def __init__(self, config, prompt_template=None):
        self.config = config
        self.device = config["device"]
        self.retriever = None
        self.evaluator = Evaluator(config)
        self.save_retrieval_cache = config["save_retrieval_cache"]
        # 如果没有给定prompt_template，则使用默认的模板
        if prompt_template is None:
            prompt_template = PromptTemplate(config)
        self.prompt_template = prompt_template

    def run(self, dataset):
        """The overall inference process of a RAG framework."""
        pass

    def evaluate(self, dataset, do_eval=True, pred_process_fun=None):
        """The evaluation process after finishing overall generation"""

        if pred_process_fun is not None:
            raw_pred = dataset.pred
            processed_pred = [pred_process_fun(pred) for pred in raw_pred]
            dataset.update_output("raw_pred", raw_pred)
            dataset.update_output("pred", processed_pred)

        if do_eval:
            # evaluate & save result
            eval_result = self.evaluator.evaluate(dataset)
            print(eval_result)

        # save retrieval cache
        if self.save_retrieval_cache:
            if self.retriever:
                self.retriever._save_cache()

        return dataset


class SequentialPipeline(BasicPipeline):
    def __init__(self, config, prompt_template=None, retriever=None, generator=None):
        """
        inference stage:
            query -> pre-retrieval -> retriever -> post-retrieval -> generator
        """

        super().__init__(config, prompt_template)
        
        if generator is None:
            self.generator = get_generator(config)
        else:
            self.generator = generator

        if retriever is None:
            self.retriever = get_retriever(config)
        else:
            self.retriever = retriever

        # TODO: add rewriter module

        self.use_fid = config["use_fid"]

        if config["refiner_name"] is not None:
            self.refiner = get_refiner(config, self.retriever, self.generator)
        else:
            self.refiner = None

    def naive_run(self, dataset, do_eval=True, pred_process_fun=None):
        # direct generation without RAG
        input_prompts = [self.prompt_template.get_string(question=q) for q in dataset.question]
        dataset.update_output("prompt", input_prompts)

        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        dataset = self.evaluate(dataset, do_eval=do_eval, pred_process_fun=pred_process_fun)
        return dataset

    def run(self, dataset, do_eval=True, pred_process_fun=None):
        input_query = dataset.question

        # 全部批量检索 然后更新数据集 添加检索结果
        retrieval_results = self.retriever.batch_search(input_query)
        dataset.update_output("retrieval_result", retrieval_results)

        if self.refiner:
            # 如果精炼器的名称包含"llmlingua"并且需要输入提示标志
            input_prompt_flag = self.refiner.input_prompt_flag
            if "llmlingua" in self.refiner.name and input_prompt_flag:
                # 为每个问题和检索结果生成输入提示
                input_prompts = [
                    self.prompt_template.get_string(question=q, retrieval_result=r)
                    for q, r in zip(dataset.question, dataset.retrieval_result)
                ]
                dataset.update_output("prompt", input_prompts)
                # 使用精炼器批量处理数据集
                input_prompts = self.refiner.batch_run(dataset)
            else:
                # 如果不需要输入提示，直接使用检索文档作为输入 批量处理
                refine_results = self.refiner.batch_run(dataset)
                # # 更新数据集的输出，添加精炼结果
                dataset.update_output("refine_result", refine_results)
                # 为每个问题和格式化的参考结果生成输入提示
                input_prompts = [
                    self.prompt_template.get_string(question=q, formatted_reference=r)
                    for q, r in zip(dataset.question, refine_results)
                ]
        # 如果没有精炼器，直接为每个问题和检索结果生成输入提示
        else:
            input_prompts = [
                self.prompt_template.get_string(question=q, retrieval_result=r)
                for q, r in zip(dataset.question, dataset.retrieval_result)
            ]   
            
        dataset.update_output("prompt", input_prompts)

        # 如果使用FiD生成，重新生成输入提示
        if self.use_fid:
            print("Use FiD generation")
            input_prompts = []
            for item in dataset:
                q = item.question
                docs = item.retrieval_result
                input_prompts.append([q + " " + doc for doc in docs])

        # 如果之前使用了精炼器，删除它以释放内存
        if self.refiner:
            del self.refiner

        # 生成答案并更新到数据集中
        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        # 评估
        dataset = self.evaluate(dataset, do_eval=do_eval, pred_process_fun=pred_process_fun)

        return dataset

    def run_with_retrieve_result(self, dataset, do_eval=True, pred_process_fun=None):
        """
        基于数据集中已有的检索结果完成生成和评估。
        跳过检索步骤，直接从数据集的 retrieval_result 字段读取检索结果。
        
        Args:
            dataset: 已经包含 retrieval_result 的数据集
            do_eval: 是否进行评估
            pred_process_fun: 预测结果处理函数
        """
        # 从每个 item 的 output 中提取检索结果
        retrieval_results = []
        for item in dataset:
            if 'retrieval_result' in item.output:
                retrieval_results.append(item.output['retrieval_result'])
            elif hasattr(item, 'retrieval_result'):
                retrieval_results.append(item.retrieval_result)
            else:
                raise ValueError(f"Item {item.id} does not have retrieval_result in output")
        
        # 更新数据集，使 retrieval_result 可以作为属性访问
        # dataset.update_output("retrieval_result", retrieval_results)

        # 直接为每个问题和检索结果生成输入提示
        input_prompts = [
            self.prompt_template.get_string(question=q, retrieval_result=r)
            for q, r in zip(dataset.question, dataset.retrieval_result)
        ]   
            
        dataset.update_output("prompt", input_prompts)

        # 如果使用FiD生成，重新生成输入提示
        if self.use_fid:
            print("Use FiD generation")
            input_prompts = []
            for item in dataset:
                q = item.question
                docs = item.retrieval_result
                input_prompts.append([q + " " + doc for doc in docs])


        # 生成答案并更新到数据集中
        pred_answer_list = self.generator.generate(input_prompts)
        dataset.update_output("pred", pred_answer_list)

        # 评估
        dataset = self.evaluate(dataset, do_eval=do_eval, pred_process_fun=pred_process_fun)

        return dataset

