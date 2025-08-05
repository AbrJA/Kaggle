using DataFrames
using CSV

df = CSV.read("BinaryClassificationBankDataset/data/train.csv", DataFrame)

using MLJ

df_schema = schema(df)
df_schema.names[findall(df_schema.scitypes .== Textual)]
coerce!(df, :job => Multiclass, :marital => Multiclass, :education => Multiclass,
            :default => Multiclass, :housing => Multiclass, :loan => Multiclass,
            :contact => Multiclass, :month => Multiclass, :poutcome => Multiclass,
            :y => Multiclass)

y, X = unpack(df, ==(:y), !=(:id); rng=123);
models(matching(X, y))

Tree = @load EvoTreeClassifier pkg=EvoTrees
tree = Tree()
mach = machine(tree, X, y)

train, test = partition(eachindex(y), 0.9);

fit!(mach, rows = train)
yhat = predict(mach, rows = test)
log_loss(yhat, y[test])

df_submit = CSV.read("BinaryClassificationBankDataset/data/test.csv", DataFrame)

coerce!(df_submit, :job => Multiclass, :marital => Multiclass, :education => Multiclass,
                   :default => Multiclass, :housing => Multiclass, :loan => Multiclass,
                   :contact => Multiclass, :month => Multiclass, :poutcome => Multiclass,
                   :y => Multiclass)

yhat = predict(mach, df_submit)

CSV.write("BinaryClassificationBankDataset/data/submit.csv", DataFrame(id = df_submit.id, y = [pdf(yhat[i], 1) for i in 1:length(yhat)]))

# I got an F1-score of 0.96 on the leaderboard with this model.
