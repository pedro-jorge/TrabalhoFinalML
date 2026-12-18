O arquivo `vllm-env/rewrite.py` reescreve os dados originais do Bode Reasoning, expandindo o raciocínio, usando o `Qwen3-32B-AWQ` e os escreve em `vllm-env/saida`; o treinamento acontece com`treino/train.py`usando o `Qwen3-8b`nos novos dados.

Para avaliar os três modelos (Qwen3-8b, Bode Reasoning, Bode Reasoning Melhorado), o arquivo `vllm-env/mathpt.py`roda as três LLMs nos dados do MATH-PT, armazenando os resultados em `vllm-env/mathpt_out`.

Por questões de conflito de pacotes, cada pasta tem seu `requirements.txt` próprio.
