import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': resolve(__dirname, 'src')
    }
  },
  server: {
    // 前端监听ip设置为 true 或 '0.0.0.0' 以监听所有网络接口
    host: '0.0.0.0', // 或直接设置为 true
    // 前端端口port
    port: 5505,
    strictPort: true,
    hmr: {
      host: '127.0.0.1',
      protocol: 'ws',
      clientPort: 5505,
      port: 5505
    },
    proxy: {
      // 后端 API 服务器​
      '/api': {
        // 前后端在同一容器中启动的话，需要用127.0.0.1；如果前后端不在同一容器中启动，则需要用后端容器的名字；均不在容器中启动，则需要用宿主机的ip
        target: 'http://127.0.0.1:5500', 
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, '/api')
      }
    }
  }
}) 


/*
解释1：
浏览器请求: http://10.1.1.20:port/api/users
    ↓
Vite 服务器 (port端口) 接收到请求
    ↓
代理规则生效：匹配到 '/api' 路径
    ↓
转发到：http://localhost:后端端口/api/users
    ↓
后端服务器 (后端端口) 处理请求并返回数据

===========================================================================
解释2：
注意：在上面的配置时使用npm run dev 启动前端项目时，还是会显示监听的是
  ➜  Local:   http://localhost:5505/
  ➜  Network: http://172.17.0.5:5505/
不用担心，这其实是 Vite 默认的显示行为 和 Docker 网络隔离共同导致的混淆。现在确实已经在监听 0.0.0.0，只是显示上写着 localhost。

===========================================================================
解释3：
target: 'http://10.1.20.200:5500', 这里的ip设置需要注意，这里设置的是后端的ip，需要分情况：
  一、如果前端直接启动在宿主机而非docker内部，则可以直接使用后端宿主机的ip比如10.1.20.200；
  二、但是如果前端启动在docker内部，又需要分两种情况：
    后端启动在和前端相同的同一个docker内部，则target这里需要设置为'http://127.0.0.1:5500'，这里的127.0.0.1指的是docker自己内部的网络；
    后端如果启动在和前端不同的docker，则target这里需要使用docker的桥接网络，在宿主机中设置docker所在容器的名字，然后前端的容器内在target这里设置比如 'http://backend:5500'

为什么容器内启动不能用宿主机ip？——因为在 Docker 容器内部访问宿主机 IP（10.1.20.200）通常是不通的，除非你在 Docker 启动时显式加了 --network host！

*/
