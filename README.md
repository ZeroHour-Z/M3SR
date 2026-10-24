## M3SR

This is the implementation of M3SR.

You can implement our model according to the following steps:

1. Prepare the processed datasets. 

   The raw [Taobao](https://tianchi.aliyun.com/dataset/649) and [IJCAI](https://tianchi.aliyun.com/dataset/42) datasets are available from Tianchi, and the raw [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) dataset is available from Kaggle. Taobao and IJCAI follow the preprocessing protocols of MB-STR and PBAT, while RetailRocket follows MBHT. The processed datasets can be obtained from the links provided by the corresponding projects. Save Taobao as `data/taobao.txt`, IJCAI as `data/ijcai.txt`, and RetailRocket as `data/retail_beh/retail_beh.train.inter` and `data/retail_beh/retail_beh.test.inter`. Running `run.py fit` will load the processed data and build the training cache.

2. Install the necessary packages. Run the command:

   ```bash
   pip install -r requirements.txt
   ```

3. To train M3SR on the three datasets, please run the following commands:

   ```bash
   python run.py fit --config configs/taobao.yaml
   python run.py fit --config configs/ijcai.yaml
   python run.py fit --config configs/retailrocket.yaml
   ```
