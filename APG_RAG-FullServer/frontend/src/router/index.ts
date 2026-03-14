import { createRouter, createWebHistory } from 'vue-router'
import Home from '../views/Home.vue'
import Login from '../views/Login.vue'
import KnowledgeBase from '../views/KnowledgeBase.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'home',
      component: Home,
      meta: { requiresAuth: true }
    },
    {
      path: '/login',
      name: 'login',
      component: Login
    },
    {
      path: '/knowledge-base',
      name: 'knowledge-base',
      component: KnowledgeBase,
      meta: { requiresAuth: true },
    },
    {
      path: '/register',
      name: 'register',
      component: Login
    }
  ]
})

const clearAuth = () => {
  localStorage.removeItem('token')
  localStorage.removeItem('user_id')
}

const isTokenValid = async (token: string) => {
  const baseUrl = import.meta.env.VITE_API_BASE_URL
  if (!baseUrl) return false

  try {
    const response = await fetch(`${baseUrl}/api/users/me`, {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    })
    return response.ok
  } catch {
    return false
  }
}

router.beforeEach(async (to) => {
  const token = localStorage.getItem('token')
  const needsAuth = Boolean(to.meta.requiresAuth)
  const isAuthPage = to.path === '/login' || to.path === '/register'

  if (!token) {
    if (needsAuth) return '/login'
    return true
  }

  const valid = await isTokenValid(token)
  if (!valid) {
    clearAuth()
    if (needsAuth) return '/login'
    return true
  }

  if (isAuthPage) return '/'
  return true
})

export default router
