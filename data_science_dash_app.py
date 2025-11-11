"""
Comprehensive Data Science Dashboard using Dash Framework
Run this in a Jupyter Notebook cell
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table, callback_context
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import base64
import io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.preprocessing import KBinsDiscretizer
import warnings
warnings.filterwarnings('ignore')

# Initialize the Dash app with Bootstrap theme
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)

# Global variable to store dataset
global_data = {'df': None, 'processed_df': None, 'X_train': None, 'X_test': None, 'y_train': None, 'y_test': None}

# ==================== NAVBAR ====================
navbar = dbc.NavbarSimple(
    children=[
        dbc.NavItem(dbc.NavLink("Home", href="/")),
        dbc.NavItem(dbc.NavLink("Univariate Analysis", href="/univariate")),
        dbc.NavItem(dbc.NavLink("Bivariate Analysis", href="/bivariate")),
        dbc.NavItem(dbc.NavLink("Preprocessing", href="/preprocessing")),
    ],
    brand="Data Science Dashboard",
    brand_href="/",
    color="primary",
    dark=True,
    className="mb-4"
)

# ==================== PAGE LAYOUTS ====================

# Landing Page Layout
landing_page = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Welcome to Data Science Dashboard", className="text-center mb-4"),
            html.Hr(),
            dbc.Card([
                dbc.CardBody([
                    html.H3("Business Use Case", className="card-title"),
                    html.P([
                        "This comprehensive data science application helps you analyze and preprocess your datasets effectively. ",
                        "It provides a complete pipeline for data exploration and preparation including:"
                    ], className="card-text"),
                    html.Ul([
                        html.Li("Data Upload and Visualization"),
                        html.Li("Univariate Analysis - Explore individual variables with various statistical visualizations"),
                        html.Li("Bivariate Analysis - Understand relationships between two variables"),
                        html.Li("Comprehensive Preprocessing Pipeline - Handle missing values, encode categorical variables, normalize data, and more"),
                    ]),
                    html.P([
                        "This tool is ideal for data scientists, analysts, and researchers who need to quickly explore and prepare data for machine learning models."
                    ], className="card-text mt-3"),
                ])
            ], className="mb-4"),
            
            # Upload Section
            dbc.Card([
                dbc.CardBody([
                    html.H4("Upload Your Dataset", className="card-title"),
                    dcc.Upload(
                        id='upload-data',
                        children=html.Div([
                            'Drag and Drop or ',
                            html.A('Select a CSV File')
                        ]),
                        style={
                            'width': '100%',
                            'height': '60px',
                            'lineHeight': '60px',
                            'borderWidth': '2px',
                            'borderStyle': 'dashed',
                            'borderRadius': '5px',
                            'textAlign': 'center',
                            'margin': '10px'
                        },
                        multiple=False
                    ),
                    html.Div(id='upload-status', className="mt-3"),
                ])
            ], className="mb-4"),
            
            # Dataset Display Section
            html.Div(id='dataset-display')
        ], width=12)
    ])
], fluid=True)

# Univariate Analysis Page
univariate_page = dbc.Container([
    html.H2("Univariate Analysis", className="text-center mb-4"),
    html.Hr(),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Select Variable"),
                    dcc.Dropdown(id='univariate-column', placeholder="Select a column"),
                    html.Hr(),
                    html.H5("Select Analysis Type"),
                    dcc.Dropdown(
                        id='univariate-plot-type',
                        options=[
                            {'label': 'Histogram', 'value': 'histogram'},
                            {'label': 'Box Plot', 'value': 'box'},
                            {'label': 'Violin Plot', 'value': 'violin'},
                            {'label': 'Count Plot (Categorical)', 'value': 'count'},
                            {'label': 'Distribution Plot', 'value': 'distribution'},
                        ],
                        value='histogram',
                        placeholder="Select plot type"
                    ),
                ])
            ])
        ], width=3),
        
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Statistical Summary"),
                    html.Div(id='univariate-stats')
                ])
            ], className="mb-3"),
            dbc.Card([
                dbc.CardBody([
                    dcc.Graph(id='univariate-plot')
                ])
            ])
        ], width=9)
    ])
], fluid=True)

# Bivariate Analysis Page
bivariate_page = dbc.Container([
    html.H2("Bivariate Analysis", className="text-center mb-4"),
    html.Hr(),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Select Variables"),
                    html.Label("X-axis Variable:"),
                    dcc.Dropdown(id='bivariate-x', placeholder="Select X variable"),
                    html.Br(),
                    html.Label("Y-axis Variable:"),
                    dcc.Dropdown(id='bivariate-y', placeholder="Select Y variable"),
                    html.Hr(),
                    html.H5("Select Analysis Type"),
                    dcc.Dropdown(
                        id='bivariate-plot-type',
                        options=[
                            {'label': 'Scatter Plot', 'value': 'scatter'},
                            {'label': 'Line Plot', 'value': 'line'},
                            {'label': 'Box Plot', 'value': 'box'},
                            {'label': 'Violin Plot', 'value': 'violin'},
                            {'label': 'Heatmap (Correlation)', 'value': 'heatmap'},
                        ],
                        value='scatter',
                        placeholder="Select plot type"
                    ),
                ])
            ])
        ], width=3),
        
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Correlation Analysis"),
                    html.Div(id='bivariate-stats')
                ])
            ], className="mb-3"),
            dbc.Card([
                dbc.CardBody([
                    dcc.Graph(id='bivariate-plot')
                ])
            ])
        ], width=9)
    ])
], fluid=True)

# Preprocessing Page
preprocessing_page = dbc.Container([
    html.H2("Data Preprocessing Pipeline", className="text-center mb-4"),
    html.Hr(),
    
    dbc.Tabs([
        # Tab 1: Missing Values
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Missing Values Analysis"),
                    html.Div(id='missing-values-info'),
                    html.Hr(),
                    html.H5("Handle Missing Values"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Column:"),
                            dcc.Dropdown(id='missing-column', placeholder="Select column"),
                        ], width=4),
                        dbc.Col([
                            html.Label("Method:"),
                            dcc.Dropdown(
                                id='missing-method',
                                options=[
                                    {'label': 'Drop Rows', 'value': 'drop'},
                                    {'label': 'Fill with Mean', 'value': 'mean'},
                                    {'label': 'Fill with Median', 'value': 'median'},
                                    {'label': 'Fill with Mode', 'value': 'mode'},
                                    {'label': 'Fill with Custom Value', 'value': 'custom'},
                                    {'label': 'Forward Fill', 'value': 'ffill'},
                                    {'label': 'Backward Fill', 'value': 'bfill'},
                                ],
                                placeholder="Select method"
                            ),
                        ], width=4),
                        dbc.Col([
                            html.Label("Custom Value (if applicable):"),
                            dbc.Input(id='missing-custom-value', type='text', placeholder="Enter value"),
                        ], width=4),
                    ]),
                    html.Br(),
                    dbc.Button("Apply Missing Value Treatment", id='apply-missing', color="primary"),
                    html.Div(id='missing-status', className="mt-3"),
                ])
            ])
        ], label="1. Missing Values"),
        
        # Tab 2: Data Types
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Data Type Information"),
                    html.Div(id='datatype-info'),
                    html.Hr(),
                    html.H5("Convert Data Types"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Column:"),
                            dcc.Dropdown(id='dtype-column', placeholder="Select column"),
                        ], width=6),
                        dbc.Col([
                            html.Label("Convert to:"),
                            dcc.Dropdown(
                                id='dtype-target',
                                options=[
                                    {'label': 'Integer', 'value': 'int'},
                                    {'label': 'Float', 'value': 'float'},
                                    {'label': 'String', 'value': 'str'},
                                    {'label': 'Datetime', 'value': 'datetime'},
                                    {'label': 'Category', 'value': 'category'},
                                ],
                                placeholder="Select data type"
                            ),
                        ], width=6),
                    ]),
                    html.Br(),
                    dbc.Button("Apply Data Type Conversion", id='apply-dtype', color="primary"),
                    html.Div(id='dtype-status', className="mt-3"),
                ])
            ])
        ], label="2. Data Types"),
        
        # Tab 3: Discretization
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Discretization (Binning)"),
                    html.P("Convert continuous variables into discrete bins"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Column:"),
                            dcc.Dropdown(id='disc-column', placeholder="Select numeric column"),
                        ], width=4),
                        dbc.Col([
                            html.Label("Number of Bins:"),
                            dbc.Input(id='disc-bins', type='number', value=5, min=2, max=20),
                        ], width=4),
                        dbc.Col([
                            html.Label("Strategy:"),
                            dcc.Dropdown(
                                id='disc-strategy',
                                options=[
                                    {'label': 'Uniform (Equal Width)', 'value': 'uniform'},
                                    {'label': 'Quantile (Equal Frequency)', 'value': 'quantile'},
                                    {'label': 'K-means', 'value': 'kmeans'},
                                ],
                                value='uniform',
                                placeholder="Select strategy"
                            ),
                        ], width=4),
                    ]),
                    html.Br(),
                    dbc.Button("Apply Discretization", id='apply-discretization', color="primary"),
                    html.Div(id='disc-status', className="mt-3"),
                ])
            ])
        ], label="3. Discretization"),
        
        # Tab 4: Normalization
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Normalization"),
                    html.P("Scale numerical columns to a standard range"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Columns:"),
                            dcc.Dropdown(id='norm-columns', multi=True, placeholder="Select numeric columns"),
                        ], width=6),
                        dbc.Col([
                            html.Label("Normalization Method:"),
                            dcc.Dropdown(
                                id='norm-method',
                                options=[
                                    {'label': 'StandardScaler (Z-score)', 'value': 'standard'},
                                    {'label': 'MinMaxScaler (0-1)', 'value': 'minmax'},
                                    {'label': 'RobustScaler', 'value': 'robust'},
                                ],
                                value='standard',
                                placeholder="Select method"
                            ),
                        ], width=6),
                    ]),
                    html.Br(),
                    dbc.Button("Apply Normalization", id='apply-normalization', color="primary"),
                    html.Div(id='norm-status', className="mt-3"),
                ])
            ])
        ], label="4. Normalization"),
        
        # Tab 5: Encoding
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Categorical Encoding"),
                    html.P("Encode categorical variables into numerical format"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select Columns:"),
                            dcc.Dropdown(id='encode-columns', multi=True, placeholder="Select categorical columns"),
                        ], width=6),
                        dbc.Col([
                            html.Label("Encoding Method:"),
                            dcc.Dropdown(
                                id='encode-method',
                                options=[
                                    {'label': 'Label Encoding', 'value': 'label'},
                                    {'label': 'One-Hot Encoding', 'value': 'onehot'},
                                ],
                                value='label',
                                placeholder="Select method"
                            ),
                        ], width=6),
                    ]),
                    html.Br(),
                    dbc.Button("Apply Encoding", id='apply-encoding', color="primary"),
                    html.Div(id='encode-status', className="mt-3"),
                ])
            ])
        ], label="5. Encoding"),
        
        # Tab 6: Train-Test Split
        dbc.Tab([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Train-Test Split"),
                    html.P("Split the dataset into training and testing sets"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Target Variable:"),
                            dcc.Dropdown(id='target-column', placeholder="Select target column"),
                        ], width=4),
                        dbc.Col([
                            html.Label("Test Size (fraction):"),
                            dbc.Input(id='test-size', type='number', value=0.2, min=0.1, max=0.5, step=0.05),
                        ], width=4),
                        dbc.Col([
                            html.Label("Random State:"),
                            dbc.Input(id='random-state', type='number', value=42),
                        ], width=4),
                    ]),
                    html.Br(),
                    dbc.Button("Perform Train-Test Split", id='apply-split', color="primary"),
                    html.Div(id='split-status', className="mt-3"),
                ])
            ])
        ], label="6. Train-Test Split"),
    ]),
    
    html.Hr(),
    dbc.Card([
        dbc.CardBody([
            html.H5("Processed Dataset Summary"),
            html.Div(id='processed-summary'),
            html.Br(),
            dbc.Button("Download Processed Data", id='download-btn', color="success"),
            dcc.Download(id='download-data'),
        ])
    ], className="mt-4"),
    
], fluid=True)

# App Layout with URL routing
app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    navbar,
    html.Div(id='page-content')
])

# ==================== CALLBACKS ====================

# URL Routing Callback
@app.callback(Output('page-content', 'children'),
              Input('url', 'pathname'))
def display_page(pathname):
    if pathname == '/univariate':
        return univariate_page
    elif pathname == '/bivariate':
        return bivariate_page
    elif pathname == '/preprocessing':
        return preprocessing_page
    else:
        return landing_page

# Upload and Display Dataset
@app.callback(
    [Output('upload-status', 'children'),
     Output('dataset-display', 'children')],
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def upload_file(contents, filename):
    if contents is None:
        return ("No file uploaded", "")
    
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        # Try to detect delimiter automatically
        decoded_str = decoded.decode('utf-8')
        
        # Try different delimiters
        try:
            # First try with automatic delimiter detection
            df = pd.read_csv(io.StringIO(decoded_str), sep=None, engine='python')
        except:
            # If that fails, try common delimiters explicitly
            for sep in [',', ';', '\t', '|']:
                try:
                    df = pd.read_csv(io.StringIO(decoded_str), sep=sep)
                    # Check if we got multiple columns (not just one)
                    if len(df.columns) > 1:
                        break
                except:
                    continue
        
        # If still only one column, it might be a delimiter issue
        if len(df.columns) == 1:
            # Try semicolon explicitly
            df = pd.read_csv(io.StringIO(decoded_str), sep=';')
        
        global_data['df'] = df.copy()
        global_data['processed_df'] = df.copy()
        
        # Dataset info
        info_card = dbc.Card([
            dbc.CardBody([
                html.H4(f"Dataset: {filename}"),
                html.P(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns"),
                html.H5("Data Preview (First 10 rows):"),
                dash_table.DataTable(
                    data=df.head(10).to_dict('records'),
                    columns=[{'name': col, 'id': col} for col in df.columns],
                    style_table={'overflowX': 'auto'},
                    style_cell={'textAlign': 'left', 'padding': '10px'},
                    style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
                    page_size=10,
                ),
                html.Hr(),
                html.H5("Dataset Information:"),
                dash_table.DataTable(
                    data=pd.DataFrame({
                        'Column': df.columns,
                        'Data Type': df.dtypes.astype(str),
                        'Non-Null Count': df.count(),
                        'Null Count': df.isnull().sum()
                    }).to_dict('records'),
                    columns=[{'name': col, 'id': col} for col in ['Column', 'Data Type', 'Non-Null Count', 'Null Count']],
                    style_table={'overflowX': 'auto'},
                    style_cell={'textAlign': 'left', 'padding': '10px'},
                    style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
                ),
            ])
        ])
        
        status = dbc.Alert(f"✓ Successfully uploaded {filename} with {len(df.columns)} columns", color="success")
        
        return (status, info_card)
    
    except Exception as e:
        error = dbc.Alert(f"Error: {str(e)}", color="danger")
        return (error, "")

# Populate univariate dropdowns
@app.callback(
    Output('univariate-column', 'options'),
    Input('url', 'pathname')
)
def update_univariate_dropdowns(pathname):
    if pathname != '/univariate' or global_data['df'] is None:
        raise PreventUpdate
    
    df = global_data['df']
    all_columns = [{'label': col, 'value': col} for col in df.columns]
    return all_columns

# Populate bivariate dropdowns
@app.callback(
    [Output('bivariate-x', 'options'),
     Output('bivariate-y', 'options')],
    Input('url', 'pathname')
)
def update_bivariate_dropdowns(pathname):
    if pathname != '/bivariate' or global_data['df'] is None:
        raise PreventUpdate
    
    df = global_data['df']
    all_columns = [{'label': col, 'value': col} for col in df.columns]
    return all_columns, all_columns

# Populate preprocessing dropdowns
@app.callback(
    [Output('missing-column', 'options'),
     Output('dtype-column', 'options'),
     Output('disc-column', 'options'),
     Output('norm-columns', 'options'),
     Output('encode-columns', 'options'),
     Output('target-column', 'options')],
    Input('url', 'pathname')
)
def update_preprocessing_dropdowns(pathname):
    if pathname != '/preprocessing' or global_data['processed_df'] is None:
        raise PreventUpdate
    
    df = global_data['processed_df']
    all_columns = [{'label': col, 'value': col} for col in df.columns]
    numeric_columns = [{'label': col, 'value': col} for col in df.select_dtypes(include=[np.number]).columns]
    categorical_columns = [{'label': col, 'value': col} for col in df.select_dtypes(include=['object', 'category']).columns]
    
    return all_columns, all_columns, numeric_columns, numeric_columns, categorical_columns, all_columns

# Univariate Analysis Callbacks
@app.callback(
    [Output('univariate-stats', 'children'),
     Output('univariate-plot', 'figure')],
    [Input('univariate-column', 'value'),
     Input('univariate-plot-type', 'value')]
)
def update_univariate(column, plot_type):
    if global_data['df'] is None or column is None or plot_type is None:
        return "Please upload data and select options", go.Figure()
    
    df = global_data['df']
    
    # Statistical summary
    if df[column].dtype in [np.float64, np.int64]:
        stats = df[column].describe().to_frame().reset_index()
        stats.columns = ['Statistic', 'Value']
        stats_table = dash_table.DataTable(
            data=stats.to_dict('records'),
            columns=[{'name': col, 'id': col} for col in stats.columns],
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
        )
    else:
        value_counts = df[column].value_counts().head(10).reset_index()
        value_counts.columns = ['Value', 'Count']
        stats_table = dash_table.DataTable(
            data=value_counts.to_dict('records'),
            columns=[{'name': col, 'id': col} for col in value_counts.columns],
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
        )
    
    # Create plot
    if plot_type == 'histogram':
        fig = px.histogram(df, x=column, title=f'Histogram of {column}')
    elif plot_type == 'box':
        fig = px.box(df, y=column, title=f'Box Plot of {column}')
    elif plot_type == 'violin':
        fig = px.violin(df, y=column, title=f'Violin Plot of {column}')
    elif plot_type == 'count':
        fig = px.bar(df[column].value_counts().head(20), title=f'Count Plot of {column}')
    elif plot_type == 'distribution':
        fig = px.histogram(df, x=column, marginal='box', title=f'Distribution of {column}')
    
    fig.update_layout(height=500)
    
    return stats_table, fig

# Bivariate Analysis Callbacks
@app.callback(
    [Output('bivariate-stats', 'children'),
     Output('bivariate-plot', 'figure')],
    [Input('bivariate-x', 'value'),
     Input('bivariate-y', 'value'),
     Input('bivariate-plot-type', 'value')]
)
def update_bivariate(x_col, y_col, plot_type):
    if global_data['df'] is None or x_col is None or y_col is None or plot_type is None:
        return "Please upload data and select options", go.Figure()
    
    df = global_data['df']
    
    # Correlation if both numeric
    stats_content = ""
    if df[x_col].dtype in [np.float64, np.int64] and df[y_col].dtype in [np.float64, np.int64]:
        corr = df[[x_col, y_col]].corr().iloc[0, 1]
        stats_content = dbc.Alert(f"Correlation: {corr:.4f}", color="info")
    else:
        stats_content = dbc.Alert("Correlation only available for numeric variables", color="secondary")
    
    # Create plot
    if plot_type == 'scatter':
        fig = px.scatter(df, x=x_col, y=y_col, title=f'{y_col} vs {x_col}')
    elif plot_type == 'line':
        fig = px.line(df, x=x_col, y=y_col, title=f'{y_col} vs {x_col}')
    elif plot_type == 'box':
        fig = px.box(df, x=x_col, y=y_col, title=f'{y_col} by {x_col}')
    elif plot_type == 'violin':
        fig = px.violin(df, x=x_col, y=y_col, title=f'{y_col} by {x_col}')
    elif plot_type == 'heatmap':
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(corr_matrix, text_auto=True, title='Correlation Heatmap',
                        labels=dict(color="Correlation"))
    
    fig.update_layout(height=500)
    
    return stats_content, fig

# Missing Values Callback
@app.callback(
    [Output('missing-values-info', 'children'),
     Output('missing-status', 'children')],
    [Input('apply-missing', 'n_clicks')],
    [State('missing-column', 'value'),
     State('missing-method', 'value'),
     State('missing-custom-value', 'value')]
)
def handle_missing_values(n_clicks, column, method, custom_value):
    if global_data['processed_df'] is None:
        return dbc.Alert("Please upload data first", color="warning"), ""
    
    df = global_data['processed_df']
    
    # Display missing values info
    missing_info = df.isnull().sum()
    missing_info = missing_info[missing_info > 0]
    
    if len(missing_info) == 0:
        info_display = dbc.Alert("No missing values found!", color="success")
    else:
        missing_df = pd.DataFrame({
            'Column': missing_info.index,
            'Missing Count': missing_info.values,
            'Percentage': (missing_info.values / len(df) * 100).round(2)
        })
        info_display = dash_table.DataTable(
            data=missing_df.to_dict('records'),
            columns=[{'name': col, 'id': col} for col in missing_df.columns],
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
        )
    
    # Handle missing values
    status = ""
    if n_clicks and column and method:
        try:
            if method == 'drop':
                df = df.dropna(subset=[column])
            elif method == 'mean':
                df[column].fillna(df[column].mean(), inplace=True)
            elif method == 'median':
                df[column].fillna(df[column].median(), inplace=True)
            elif method == 'mode':
                df[column].fillna(df[column].mode()[0], inplace=True)
            elif method == 'custom' and custom_value:
                df[column].fillna(custom_value, inplace=True)
            elif method == 'ffill':
                df[column].fillna(method='ffill', inplace=True)
            elif method == 'bfill':
                df[column].fillna(method='bfill', inplace=True)
            
            global_data['processed_df'] = df
            status = dbc.Alert(f"✓ Successfully handled missing values in {column}", color="success")
        except Exception as e:
            status = dbc.Alert(f"Error: {str(e)}", color="danger")
    
    return info_display, status

# Data Type Callback
@app.callback(
    [Output('datatype-info', 'children'),
     Output('dtype-status', 'children')],
    [Input('apply-dtype', 'n_clicks')],
    [State('dtype-column', 'value'),
     State('dtype-target', 'value')]
)
def handle_datatypes(n_clicks, column, target_type):
    if global_data['processed_df'] is None:
        return dbc.Alert("Please upload data first", color="warning"), ""
    
    df = global_data['processed_df']
    
    # Display data type info
    dtype_df = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes.astype(str),
        'Sample Value': [str(df[col].iloc[0]) if len(df) > 0 else '' for col in df.columns]
    })
    
    dtype_display = dash_table.DataTable(
        data=dtype_df.to_dict('records'),
        columns=[{'name': col, 'id': col} for col in dtype_df.columns],
        style_cell={'textAlign': 'left'},
        style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
        page_size=10,
    )
    
    # Convert data type
    status = ""
    if n_clicks and column and target_type:
        try:
            if target_type == 'int':
                df[column] = df[column].astype(int)
            elif target_type == 'float':
                df[column] = df[column].astype(float)
            elif target_type == 'str':
                df[column] = df[column].astype(str)
            elif target_type == 'datetime':
                df[column] = pd.to_datetime(df[column])
            elif target_type == 'category':
                df[column] = df[column].astype('category')
            
            global_data['processed_df'] = df
            status = dbc.Alert(f"✓ Successfully converted {column} to {target_type}", color="success")
        except Exception as e:
            status = dbc.Alert(f"Error: {str(e)}", color="danger")
    
    return dtype_display, status

# Discretization Callback
@app.callback(
    Output('disc-status', 'children'),
    [Input('apply-discretization', 'n_clicks')],
    [State('disc-column', 'value'),
     State('disc-bins', 'value'),
     State('disc-strategy', 'value')]
)
def apply_discretization(n_clicks, column, n_bins, strategy):
    if not n_clicks or global_data['processed_df'] is None or column is None:
        return ""
    
    try:
        df = global_data['processed_df']
        discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy)
        df[f'{column}_binned'] = discretizer.fit_transform(df[[column]])
        global_data['processed_df'] = df
        
        return dbc.Alert(f"✓ Successfully discretized {column} into {n_bins} bins using {strategy} strategy. New column: {column}_binned", color="success")
    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")

# Normalization Callback
@app.callback(
    Output('norm-status', 'children'),
    [Input('apply-normalization', 'n_clicks')],
    [State('norm-columns', 'value'),
     State('norm-method', 'value')]
)
def apply_normalization(n_clicks, columns, method):
    if not n_clicks or global_data['processed_df'] is None or not columns:
        return ""
    
    try:
        df = global_data['processed_df']
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        
        df[columns] = scaler.fit_transform(df[columns])
        global_data['processed_df'] = df
        
        return dbc.Alert(f"✓ Successfully normalized {len(columns)} columns using {method} method", color="success")
    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")

# Encoding Callback
@app.callback(
    Output('encode-status', 'children'),
    [Input('apply-encoding', 'n_clicks')],
    [State('encode-columns', 'value'),
     State('encode-method', 'value')]
)
def apply_encoding(n_clicks, columns, method):
    if not n_clicks or global_data['processed_df'] is None or not columns:
        return ""
    
    try:
        df = global_data['processed_df']
        
        if method == 'label':
            for col in columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
        elif method == 'onehot':
            df = pd.get_dummies(df, columns=columns, prefix=columns)
        
        global_data['processed_df'] = df
        
        return dbc.Alert(f"✓ Successfully encoded {len(columns)} columns using {method} encoding", color="success")
    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")

# Train-Test Split Callback
@app.callback(
    Output('split-status', 'children'),
    [Input('apply-split', 'n_clicks')],
    [State('target-column', 'value'),
     State('test-size', 'value'),
     State('random-state', 'value')]
)
def apply_train_test_split(n_clicks, target, test_size, random_state):
    if not n_clicks or global_data['processed_df'] is None or target is None:
        return ""
    
    try:
        df = global_data['processed_df']
        X = df.drop(columns=[target])
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        global_data['X_train'] = X_train
        global_data['X_test'] = X_test
        global_data['y_train'] = y_train
        global_data['y_test'] = y_test
        
        return dbc.Alert([
            html.H5("✓ Train-Test Split Successful"),
            html.P(f"Training set: {len(X_train)} samples"),
            html.P(f"Test set: {len(X_test)} samples"),
            html.P(f"Features: {X_train.shape[1]}"),
        ], color="success")
    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")

# Processed Summary Callback
@app.callback(
    Output('processed-summary', 'children'),
    [Input('url', 'pathname')]
)
def update_processed_summary(pathname):
    if global_data['processed_df'] is None:
        return dbc.Alert("No processed data available", color="info")
    
    df = global_data['processed_df']
    
    summary = dbc.Card([
        dbc.CardBody([
            html.H5("Current Dataset Status:"),
            html.P(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns"),
            html.P(f"Missing Values: {df.isnull().sum().sum()}"),
            html.P(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"),
            html.Hr(),
            html.H6("Column Types:"),
            html.P(f"Numeric: {len(df.select_dtypes(include=[np.number]).columns)}"),
            html.P(f"Categorical: {len(df.select_dtypes(include=['object', 'category']).columns)}"),
        ])
    ])
    
    return summary

# Download Callback
@app.callback(
    Output('download-data', 'data'),
    Input('download-btn', 'n_clicks'),
    prevent_initial_call=True
)
def download_processed_data(n_clicks):
    if global_data['processed_df'] is not None:
        return dcc.send_data_frame(global_data['processed_df'].to_csv, "processed_data.csv", index=False)

# ==================== RUN APP ====================

# Expose the server for cloud deployment (Render, Heroku, etc.)
server = app.server

if __name__ == '__main__':
    # Try to find an available port
    import socket
    
    def find_free_port(start_port=8050, max_attempts=10):
        """Find an available port starting from start_port"""
        for port in range(start_port, start_port + max_attempts):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(('', port))
                    return port
            except OSError:
                continue
        return None
    
    # Find available port
    port = find_free_port(8050)
    
    if port:
        print(f"\n{'='*60}")
        print(f"🚀 Data Science Dashboard is starting...")
        print(f"{'='*60}")
        print(f"\n📊 Open your browser and go to:")
        print(f"   ➜  http://localhost:{port}")
        print(f"   ➜  http://127.0.0.1:{port}")
        print(f"\n⚠️  Press Ctrl+C to stop the server")
        print(f"{'='*60}\n")
        
        app.run_server(debug=True, host='0.0.0.0', port=port)
    else:
        print("❌ Could not find an available port. Please close some applications and try again.")
