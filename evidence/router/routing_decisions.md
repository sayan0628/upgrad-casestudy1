# Router decisions

Mode: live-openrouter

| query | route | reason | model called |
|---|---|---|---|
| what does E-4021 mean | haiku | literal lookup of an error code, SKU or version | anthropic/claude-haiku-5.5 |
| how do I factory reset my router | sonnet | high-risk procedure (factory reset, reset): needs the stronger model | anthropic/claude-sonnet-5.5 |
| compare the S50 backup retention with the cloud event history and explain the difference | sonnet | multi-hop or comparison question | no call |
| my router light is red and it says no link | haiku | simple paraphrase with clear retrieval | no call |
